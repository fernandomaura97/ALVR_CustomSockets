// Note: for StreamSocket, the client uses a server socket, the server uses a client socket.
// This is because of certificate management. The server needs to trust a client and its certificate
//
// StreamSender and StreamReceiver endpoints allow for convenient conversion of the header to/from
// bytes while still handling the additional byte buffer with zero copies and extra allocations.

// Performance analysis:
// We want to minimize the transmission time for various sizes of packets.
// The current code locks the write socket *per shard* and not *per packet*. This leds to the best
// performance outcome given that the possible packets can be either very small (one shard) or very
// large (hundreds/thousands of shards, for video). if we don't allow interleaving shards, a very
// small packet will need to wait a long time before getting received if there was an ongoing
// transmission of a big packet before. If we allow interleaving shards, small packets can be
// transmitted quicker, with only minimal latency increase for the ongoing transmission of the big
// packet.
// Note: We can't clone the underlying socket for each StreamSender and the mutex around the socket
// cannot be removed. This is because we need to make sure at least shards are written whole.

mod tcp;
mod udp;

use alvr_common::{
    AnyhowToCon, ConResult, ToCon, anyhow::Result, parking_lot::Mutex,
};
use alvr_session::{DscpTos, SocketBufferConfig, SocketProtocol};
use bincode::config;
use serde::{Serialize, de::DeserializeOwned};
use std::{
    cmp::Ordering,
    collections::{HashMap, BTreeMap},
    marker::PhantomData,
    mem,
    net::{IpAddr, TcpListener, UdpSocket},
    ops::{Deref, DerefMut},
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

///////// PR CONSTS ///////////////


pub const ORIGINAL_SOCKETRX_BEHAVIOR: bool = true; 
pub const DURATION_DEADLINE_F64_SECONDS: f64 = 0.3; 

pub const JITTER_BUFFER_WINDOW_F64_SECONDS: f64 = 0.3;
pub const TARGET_JITTERED_FRAMES: usize = 4; // This doesn't affect the speed when frames come in order, and so won't affect MTP latency except when there is jitter. it configures the nº of reconstructed packets
                                            //   to hold before sending one of them even if out of order
                                            //   Setting this to high number of packets (3-5) leaves more jitter tolerance (at the cost of more memory usage, and possibly hitting deadlines aka more MTP with max on DURATION_DEADLINE_F64_SECONDS ) 
///////////////////////////////////
trait MultiplexedSocketWriter {
    // Note: consts are not trait-safe, we require a method
    fn payload_offset(&self) -> usize;

    fn send(&mut self, stream_id: u16, packet_index: u32, buffer: &mut Vec<u8>) -> Result<()>;
}

struct ReconstructedPacket {
    index: u32,
    buffer: Vec<u8>,

}

struct StreamRecvQueues {
    used_buffer_sender: mpsc::Sender<Vec<u8>>,
    used_buffer_receiver: mpsc::Receiver<Vec<u8>>,
    packet_queue: mpsc::Sender<ReconstructedPacket>,
    report_loss_sender: mpsc::Sender<(u16, u16)>, 
}

trait MultiplexedSocketReader {
    fn payload_offset(&self) -> usize;

    fn recv(&mut self, stream_queues: &HashMap<u16, StreamRecvQueues>) -> ConResult;
}

/// Memory buffer that contains a hidden prefix
#[derive(Default)]
pub struct Buffer<H = ()> {
    inner: Vec<u8>,
    raw_payload_offset: usize, // this corresponds to prefix + header
    _phantom: PhantomData<H>,
}

impl<H> Deref for Buffer<H> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.inner[self.raw_payload_offset..]
    }
}

impl<H> DerefMut for Buffer<H> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner[self.raw_payload_offset..]
    }
}

#[derive(Clone)]
pub struct StreamSender<H> {
    inner: Arc<Mutex<Box<dyn MultiplexedSocketWriter + Send>>>,
    stream_id: u16,
    payload_offset: usize,
    next_packet_index: u32,
    used_buffers: Vec<Vec<u8>>,
    _phantom: PhantomData<H>,
}

impl<H> StreamSender<H> {
    /// Shard and send a buffer with zero copies and zero allocations.
    /// The prefix of each shard is written over the previously sent shard to avoid reallocations.
    pub fn send(&mut self, mut buffer: Buffer<H>) -> Result<()> {
        self.inner
            .lock()
            .send(self.stream_id, self.next_packet_index, &mut buffer.inner)?;

        self.used_buffers.push(buffer.inner);

        self.next_packet_index = self.next_packet_index.wrapping_add(1);

        Ok(())
    }
}

impl<H: Serialize> StreamSender<H> {
    pub fn get_buffer(&mut self, header: &H, raw_payload_len: usize) -> Result<Buffer<H>> {
        let mut buffer = self.used_buffers.pop().unwrap_or_default();

        buffer.resize(self.payload_offset, 0);

        let encoded_payload_size =
            bincode::serde::encode_into_std_write(header, &mut buffer, config::standard())?;

        let raw_payload_offset = self.payload_offset + encoded_payload_size;

        buffer.resize(raw_payload_offset + raw_payload_len, 0);

        Ok(Buffer {
            inner: buffer,
            raw_payload_offset,
            _phantom: PhantomData,
        })
    }

    pub fn send_header_with_payload(&mut self, header: &H, raw_payload: &[u8]) -> Result<()> {
        let mut buffer = self.get_buffer(header, raw_payload.len())?;
        buffer.copy_from_slice(raw_payload);
        self.send(buffer)
    }

    pub fn send_header(&mut self, header: &H) -> Result<()> {
        self.send_header_with_payload(header, &[])
    }
}

pub struct ReceiverData<H> {
    buffer: Vec<u8>,
    payload_offset: usize,
    used_buffer_queue: mpsc::Sender<Vec<u8>>,
    had_packet_loss: bool,
    _phantom: PhantomData<H>,
}

impl<H> ReceiverData<H> {
    pub fn had_packet_loss(&self) -> bool {
        self.had_packet_loss
    }
}

impl<H: DeserializeOwned> ReceiverData<H> {
    pub fn get(&self) -> Result<(H, &[u8])> {
        let payload = &self.buffer[self.payload_offset..];

        let (header, decoded_size) =
            bincode::serde::decode_from_slice(payload, config::standard())?;

        Ok((header, &payload[decoded_size..]))
    }

    pub fn get_header(&self) -> Result<H> {
        Ok(self.get()?.0)
    }
}

impl<H> Drop for ReceiverData<H> {
    fn drop(&mut self) {
        self.used_buffer_queue
            .send(mem::take(&mut self.buffer))
            .ok();
    }
}

pub struct StreamReceiver<H> {
    payload_offset: usize,
    packet_receiver: mpsc::Receiver<ReconstructedPacket>,
    loss_report_receiver: mpsc::Receiver<(u16,u16)>, /// Tuple of (missing_shards, expected_shards) 
    used_buffer_queue: mpsc::Sender<Vec<u8>>,
    last_packet_index: Option<u32>,
    _phantom: PhantomData<H>,

    reordering_buffer: BTreeMap<u32, ReconstructedPacket>,
    next_expected_index: u32,
    jitter_deadline: Option<Instant>,
}

// Wrapping comparison for packet indices.
// Problem: packet indices have a finite bit-width and we have to wrap around upon reaching the
// maximum value. This function provides proper ordering capability when wrapping around. The
// maximum index distance that two packets can have is u32::MAX / 2 (which is plenty for any
// reasonable circumstance).
fn wrapping_cmp(lhs: u32, rhs: u32) -> Ordering {
    const LOWER_BOUND: u32 = u32::MAX / 4;
    const UPPER_BOUND: u32 = u32::MAX - LOWER_BOUND;

    if lhs < LOWER_BOUND && rhs > UPPER_BOUND {
        // lhs wrapped around, so its "unwrapped" value would be `lhs as u64 + u32::MAX`
        Ordering::Greater
    } else if lhs > UPPER_BOUND && rhs < LOWER_BOUND {
        // rhs wrapped around
        Ordering::Less
    } else {
        lhs.cmp(&rhs)
    }
}

impl<H: DeserializeOwned + Serialize> StreamReceiver<H> {
    pub fn recv(&mut self, timeout: Duration) -> ConResult<ReceiverData<H>> {
       
        let mut had_packet_loss = false;
        
        // PR: TODO: A check for VIDEO stream here taken from stream_id, and applying this logic only for video. 
        loop {
             // let now = || -> f64 {                       //  PR: Not entirely sure if Instant or Unix epoch time is best at this point,
                                                            //  both work I guess? .
            //     std::time::SystemTime::now()
            //         .duration_since(std::time::UNIX_EPOCH)
            //         .unwrap_or_default()
            //         .as_secs_f64()
            // };
            let now = Instant::now();  

            
            // 1. Accumulate UDP shard loss reports
            // We check this every iteration to ensure we capture physical layer loss
            for (_missing, _expected) in self.loss_report_receiver.try_iter() {
                had_packet_loss = true;
                alvr_common::warn!("Network layer loss: {}/{}", _missing, _expected);
            }

            if !ORIGINAL_SOCKETRX_BEHAVIOR {
                // --- JITTER BUFFER LOGIC ---
                // A. Happy Path: Do we have the EXACT next packet?
                if let Some(packet) = self.reordering_buffer.remove(&self.next_expected_index) {
                    self.next_expected_index = self.next_expected_index.wrapping_add(1);
                    self.last_packet_index = Some(packet.index);
                    
                    // If buffer is empty, ensure deadline is cleared
                    if self.reordering_buffer.is_empty() { self.jitter_deadline = None; }

                    return Ok(ReceiverData {
                        buffer: packet.buffer,
                        payload_offset: self.payload_offset,
                        used_buffer_queue: self.used_buffer_queue.clone(),
                        had_packet_loss, 
                        _phantom: PhantomData,
                    });
                }

                // B. Latency Rule: If we have >= 2 frames and they are out of order, don't wait. Force send the oldest.
                if self.reordering_buffer.len() >= TARGET_JITTERED_FRAMES {
                    if let Some((&idx, _)) = self.reordering_buffer.iter().next() {
                        let packet = self.reordering_buffer.remove(&idx).unwrap();
                        
                        // We are jumping from next_expected -> idx. This is a sequence loss.
                        had_packet_loss = true; 
                        
                        self.next_expected_index = idx.wrapping_add(1);
                        self.last_packet_index = Some(packet.index);
                        
                        // We still have at least 1 packet left, so we might keep the deadline or reset it
                        // usually best to clear and let the next loop iteration decide
                        if self.reordering_buffer.is_empty() { self.jitter_deadline = None; }

                        return Ok(ReceiverData {
                            buffer: packet.buffer,
                            payload_offset: self.payload_offset,
                            used_buffer_queue: self.used_buffer_queue.clone(),
                            had_packet_loss: true,
                            _phantom: PhantomData,
                        });
                    }
                }

                // C. Deadline Rule: If we are here, we have 0 or 1 packet.
                // If we have 1 packet (which is a Gap, otherwise Case A would have caught it), 
                // check if the deadline has passed.
                if let Some(deadline) = self.jitter_deadline {
                    if now > deadline {
                        // Timeout hit! Force pop the packet.
                        if let Some((&idx, _)) = self.reordering_buffer.iter().next() {
                            let packet = self.reordering_buffer.remove(&idx).unwrap();
                            
                            // We hit deadline and are skipping. Report loss.
                            had_packet_loss = true;
                            
                            self.next_expected_index = idx.wrapping_add(1);
                            self.last_packet_index = Some(packet.index);
                            self.jitter_deadline = None;

                            return Ok(ReceiverData {
                                buffer: packet.buffer,
                                payload_offset: self.payload_offset,
                                used_buffer_queue: self.used_buffer_queue.clone(),
                                had_packet_loss: true,
                                _phantom: PhantomData,
                            });
                        }
                    }
                }
            }

            // 2. Calculate Timeout for Network Recv
            // If we have a jitter deadline, we wait for min(user_timeout, time_left_on_deadline)
            let recv_timeout = if !ORIGINAL_SOCKETRX_BEHAVIOR {
                if let Some(deadline) = self.jitter_deadline {
                    deadline.checked_duration_since(Instant::now()).unwrap_or(Duration::ZERO)
                } else {
                    timeout
                }
            } else {
                timeout
            };

            // 3. Wait for new packets
            match self.packet_receiver.recv_timeout(recv_timeout) {
                Ok(packet) => {
                    if ORIGINAL_SOCKETRX_BEHAVIOR {
                        if let Some(last_idx) = self.last_packet_index {
                            match wrapping_cmp(packet.index, last_idx.wrapping_add(1)) {
                                Ordering::Equal => (),
                                Ordering::Greater => had_packet_loss = true,
                                Ordering::Less => {
                                    self.used_buffer_queue.send(packet.buffer).to_con()?;
                                    continue;
                                }
                            }
                        }
                        self.last_packet_index = Some(packet.index);
                        return Ok(ReceiverData {
                            buffer: packet.buffer,
                            payload_offset: self.payload_offset,
                            used_buffer_queue: self.used_buffer_queue.clone(),
                            had_packet_loss,
                            _phantom: PhantomData,
                        });
                    } else {
                        // --- NEW BEHAVIOR: Handle Incoming Packet ---
                        
                        // Bootstrap: If first packet ever
                        if self.last_packet_index.is_none() && self.reordering_buffer.is_empty() {
                            self.next_expected_index = packet.index;
                        }

                        match wrapping_cmp(packet.index, self.next_expected_index) {
                            Ordering::Less => {
                                // Late packet: We already processed past this. Discard.
                                self.used_buffer_queue.send(packet.buffer).ok();
                                continue;
                            }
                            Ordering::Equal => {
                                // Perfect Sequence! Return immediately.
                                self.next_expected_index = self.next_expected_index.wrapping_add(1);
                                self.last_packet_index = Some(packet.index);
                                return Ok(ReceiverData {
                                    buffer: packet.buffer,
                                    payload_offset: self.payload_offset,
                                    used_buffer_queue: self.used_buffer_queue.clone(),
                                    had_packet_loss,
                                    _phantom: PhantomData,
                                });
                            }
                            Ordering::Greater => {
                                // Future packet (Gap detected).
                                // Store it.
                                self.reordering_buffer.insert(packet.index, packet);
                                
                                // If this is the *only* packet in the buffer (size 1), start the timer.
                                // If size became 2, the next loop iteration (Case B) will flush it immediately.
                                if self.reordering_buffer.len() == 1 {
                                    self.jitter_deadline = Some(Instant::now() + Duration::from_secs_f64(JITTER_BUFFER_WINDOW_F64_SECONDS));        
                                }
                                
                                // Loop again. 
                                // - If len >= 2, Case B will trigger.
                                // - If len == 1, Case C (Deadline) will trigger eventually.
                                continue; 
                            }
                        }
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if ORIGINAL_SOCKETRX_BEHAVIOR {
                        return alvr_common::try_again();
                    }
                    
                    // If we timed out, loop again.
                    // - If we have a deadline, the next "Case C" will catch it.
                    // - If we have no buffer and no deadline, we genuinely timed out.
                    if self.reordering_buffer.is_empty() {
                        return alvr_common::try_again();
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return alvr_common::try_again(),
            }
        }
    }
}

pub enum StreamSocketBuilder {
    Tcp(TcpListener),
    Udp(UdpSocket),
}

impl StreamSocketBuilder {
    pub fn listen_for_server(
        timeout: Duration,
        port: u16,
        stream_socket_config: SocketProtocol,
        stream_tos_config: Option<DscpTos>,
        buffer_config: SocketBufferConfig,
    ) -> Result<Self> {
        Ok(match stream_socket_config {
            SocketProtocol::Udp => {
                StreamSocketBuilder::Udp(udp::bind(port, stream_tos_config, buffer_config)?)
            }
            SocketProtocol::Tcp => StreamSocketBuilder::Tcp(tcp::bind(
                timeout,
                port,
                stream_tos_config,
                buffer_config,
            )?),
        })
    }

    pub fn accept_from_server(
        self,
        server_ip: IpAddr,
        port: u16,
        max_packet_size: usize,
        timeout: Duration,
    ) -> ConResult<StreamSocket> {
        let (send_socket, receive_socket) = match self {
            StreamSocketBuilder::Udp(socket) => {
                udp::connect(&socket, server_ip, port, timeout).to_con()?;
                udp::split_multiplexed(socket, max_packet_size).to_con()?
            }
            StreamSocketBuilder::Tcp(listener) => {
                let socket = tcp::accept_from_server(&listener, Some(server_ip), timeout)?;
                tcp::split_multiplexed(socket, timeout).to_con()?
            }
        };

        Ok(StreamSocket {
            send_socket: Arc::new(Mutex::new(send_socket)),
            receive_socket,
            queues: HashMap::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn connect_to_client(
        timeout: Duration,
        client_ip: IpAddr,
        port: u16,
        protocol: SocketProtocol,
        dscp: Option<DscpTos>,
        buffer_config: SocketBufferConfig,
        max_packet_size: usize,
    ) -> ConResult<StreamSocket> {
        let (send_socket, receive_socket) = match protocol {
            SocketProtocol::Udp => {
                let socket = udp::bind(port, dscp, buffer_config).to_con()?;
                udp::connect(&socket, client_ip, port, timeout).to_con()?;
                udp::split_multiplexed(socket, max_packet_size).to_con()?
            }
            SocketProtocol::Tcp => {
                let socket = tcp::connect_to_client(timeout, &[client_ip], port, buffer_config)?;
                tcp::split_multiplexed(socket, timeout).to_con()?
            }
        };

        Ok(StreamSocket {
            send_socket: Arc::new(Mutex::new(send_socket)),
            receive_socket,
            queues: HashMap::new(),
        })
    }
}

pub struct StreamSocket {
    send_socket: Arc<Mutex<Box<dyn MultiplexedSocketWriter + Send>>>,
    receive_socket: Box<dyn MultiplexedSocketReader + Send>,
    queues: HashMap<u16, StreamRecvQueues>,
}

impl StreamSocket {
    pub fn request_stream<T>(&self, stream_id: u16) -> StreamSender<T> {
        StreamSender {
            inner: Arc::clone(&self.send_socket),
            stream_id,
            payload_offset: self.send_socket.lock().payload_offset(),
            next_packet_index: 0,
            used_buffers: vec![],
            _phantom: PhantomData,
        }
    }

    // max_concurrent_buffers: number of buffers allocated by this call which will be reused to
    // receive packets for this stream ID. If packets are not read fast enough, the shards received
    // for this particular stream will be discarded
    pub fn subscribe_to_stream<T>(
        &mut self,
        stream_id: u16,
        max_concurrent_buffers: usize,
    ) -> StreamReceiver<T> {
        let (packet_sender, packet_receiver) = mpsc::channel();
        let (used_buffer_sender, used_buffer_receiver) = mpsc::channel();

        let (report_loss_sender, loss_report_receiver) = mpsc::channel(); 

        for _ in 0..max_concurrent_buffers {
            used_buffer_sender.send(vec![]).ok();
        }

        self.queues.insert(
            stream_id,
            StreamRecvQueues {
                used_buffer_sender: used_buffer_sender.clone(),
                used_buffer_receiver,
                packet_queue: packet_sender,
                report_loss_sender, 
            },
        );

        StreamReceiver {
            payload_offset: self.receive_socket.payload_offset(),
            packet_receiver,
            loss_report_receiver, 
            used_buffer_queue: used_buffer_sender,
            last_packet_index: None,
            _phantom: PhantomData,

            reordering_buffer: BTreeMap::new(),
            next_expected_index: 0, // Will be synced on first packet
            jitter_deadline: None,
        }
    }

    pub fn recv(&mut self) -> ConResult {
        self.receive_socket.recv(&self.queues)
    }
}
