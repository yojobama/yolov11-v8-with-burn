//! Local patch (burn-test): large host-to-device uploads on a second Vulkan queue.
//!
//! wgpu drives one queue, so an upload (`queue.write_buffer`) is a PCIe copy in line with the kernels: it waits for
//! everything queued before it, and everything after waits for it. With `CUBECL_WGPU_UPLOAD_QUEUE=transfer` (the
//! SDMA family, which RADV only exposes with `RADV_PERFTEST=transfer_queue`) or `=compute` (the async compute
//! family), large uploads instead go:
//!
//! 1. host -> staging slot (memcpy into mapped host-visible memory);
//! 2. staging -> landing slot on the second queue (the PCIe copy), signalling the `copied` timeline semaphore;
//! 3. landing -> the tensor's pooled memory on wgpu's queue (a VRAM-to-VRAM copy), in its own command buffer recorded
//!    with raw Vulkan (wgpu forbids mixing raw commands into its own encoders) between two global memory barriers,
//!    submitted right after the stream's pending work: submission order and the barriers order it after everything
//!    before and before everything after, as an upload is in the stream. That submission waits for `copied` and
//!    signals `consumed`.
//!
//! Only the landing slots are shared between the queues (`CONCURRENT` sharing, so no ownership transfers), never pooled
//! tensor memory: the pool reuses memory that queued kernels may still read, which only wgpu's queue orders. wgpu
//! never sees the slots. A slot is reused after `consumed` passes its value (the second queue waits for it too, so
//! the copies into a slot are ordered on the GPU); there are [`SLOTS`] of them.

use ash::vk;
use std::sync::{Mutex, OnceLock};

/// Uploads at least this large take the second queue.
pub(crate) const MIN_BYTES: usize = 1 << 20;
const SLOTS: usize = 3;

/// The second queue, as opened at device creation.
pub(crate) struct QueueInit {
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub family: u32,
    pub main_family: u32,
    pub memory: vk::PhysicalDeviceMemoryProperties,
}

/// Which family the second queue comes from, by `CUBECL_WGPU_UPLOAD_QUEUE`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Wanted {
    Transfer,
    Compute,
}

pub(crate) fn wanted() -> Option<Wanted> {
    match std::env::var("CUBECL_WGPU_UPLOAD_QUEUE").as_deref() {
        Ok("transfer") => Some(Wanted::Transfer),
        Ok("compute") => Some(Wanted::Compute),
        Ok("off") | Ok("0") | Ok("") | Err(_) => None,
        Ok(other) => panic!("CUBECL_WGPU_UPLOAD_QUEUE={other}: expected transfer, compute or off"),
    }
}

/// The family to open for `wanted`: transfer-only, or compute without graphics.
pub(crate) fn pick_family(families: &[vk::QueueFamilyProperties], wanted: Wanted) -> Option<u32> {
    families
        .iter()
        .position(|f| {
            let fl = f.queue_flags;
            match wanted {
                Wanted::Transfer => {
                    fl.contains(vk::QueueFlags::TRANSFER) && !fl.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                }
                Wanted::Compute => fl.contains(vk::QueueFlags::COMPUTE) && !fl.contains(vk::QueueFlags::GRAPHICS),
            }
        })
        .map(|i| i as u32)
}

static STATE: OnceLock<Mutex<Uploader>> = OnceLock::new();

/// Called once at device creation when a second queue was opened.
pub(crate) fn install(init: QueueInit) {
    let up = unsafe { Uploader::new(init) };
    match up {
        Ok(up) => {
            log::info!("cubecl-wgpu: large uploads on queue family {}", up.init.family);
            let _ = STATE.set(Mutex::new(up));
        }
        Err(e) => log::warn!("cubecl-wgpu: second upload queue unavailable ({e:?})"),
    }
}

pub(crate) fn get() -> Option<&'static Mutex<Uploader>> {
    STATE.get()
}

struct Slot {
    cap: u64,
    staging: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    mapped: *mut u8,
    landing: vk::Buffer,
    landing_mem: vk::DeviceMemory,
    cmd: vk::CommandBuffer,
    /// `consumed` value that frees this slot (0: free).
    consumed_at: u64,
}

pub(crate) struct Uploader {
    init: QueueInit,
    pool: vk::CommandPool,
    /// Signalled by the second queue when a copy into a landing slot is done.
    pub(crate) copied: vk::Semaphore,
    /// Signalled by wgpu's queue when a copy out of a landing slot is done.
    pub(crate) consumed: vk::Semaphore,
    next_copied: u64,
    next_consumed: u64,
    slots: Vec<Slot>,
    next_slot: usize,
}

// The raw handles are only used under the mutex.
unsafe impl Send for Uploader {}

/// What the stream records and attaches after [`Uploader::upload`].
pub(crate) struct Pending {
    pub landing: vk::Buffer,
    pub size: u64,
    pub copied: u64,
    pub consumed: u64,
}

impl Uploader {
    unsafe fn new(init: QueueInit) -> Result<Self, vk::Result> {
        let d = &init.device;
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(init.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let timeline = || unsafe {
            let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)
        };
        let (copied, consumed) = (timeline()?, timeline()?);
        let cmds = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(SLOTS as u32),
            )?
        };
        let slots = cmds
            .into_iter()
            .map(|cmd| Slot {
                cap: 0,
                staging: vk::Buffer::null(),
                staging_mem: vk::DeviceMemory::null(),
                mapped: std::ptr::null_mut(),
                landing: vk::Buffer::null(),
                landing_mem: vk::DeviceMemory::null(),
                cmd,
                consumed_at: 0,
            })
            .collect();
        Ok(Self { init, pool, copied, consumed, next_copied: 0, next_consumed: 0, slots, next_slot: 0 })
    }

    fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        let m = &self.init.memory;
        (0..m.memory_type_count).find(|&i| bits & (1 << i) != 0 && m.memory_types[i as usize].property_flags.contains(flags))
    }

    unsafe fn buffer(&self, size: u64, flags: vk::MemoryPropertyFlags) -> Result<(vk::Buffer, vk::DeviceMemory), vk::Result> {
        let d = &self.init.device;
        let families = [self.init.main_family, self.init.family];
        let buf = unsafe {
            d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(&families),
                None,
            )?
        };
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let ty = self.memory_type(req.memory_type_bits, flags).ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
        let mem = unsafe {
            d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None)?
        };
        unsafe { d.bind_buffer_memory(buf, mem, 0)? };
        Ok((buf, mem))
    }

    /// Make slot `i` hold at least `size` bytes (it must be free).
    unsafe fn ensure(&mut self, i: usize, size: u64) -> Result<(), vk::Result> {
        if self.slots[i].cap >= size {
            return Ok(());
        }
        let cap = size.next_power_of_two().max(MIN_BYTES as u64);
        let d = self.init.device.clone();
        {
            let s = &mut self.slots[i];
            unsafe {
                if s.cap > 0 {
                    d.unmap_memory(s.staging_mem);
                    d.destroy_buffer(s.staging, None);
                    d.free_memory(s.staging_mem, None);
                    d.destroy_buffer(s.landing, None);
                    d.free_memory(s.landing_mem, None);
                }
            }
            s.cap = 0;
        }
        let (staging, staging_mem) =
            unsafe { self.buffer(cap, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)? };
        let mapped = unsafe { d.map_memory(staging_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? } as *mut u8;
        let (landing, landing_mem) = unsafe { self.buffer(cap, vk::MemoryPropertyFlags::DEVICE_LOCAL)? };
        let s = &mut self.slots[i];
        *s = Slot {
            cap,
            staging,
            staging_mem,
            mapped,
            landing,
            landing_mem,
            cmd: s.cmd,
            consumed_at: 0,
        };
        Ok(())
    }

    /// The device, for recording the copy out of a slot.
    pub(crate) fn device(&self) -> &ash::Device {
        &self.init.device
    }

    /// Copy `data` to a landing slot on the second queue. The caller submits the copy out of `landing` into the
    /// tensor on wgpu's queue, waiting for `copied` and signalling `consumed`, before the next call.
    pub(crate) fn upload(&mut self, data: &[u8]) -> Result<Pending, vk::Result> {
        let i = self.next_slot;
        self.next_slot = (i + 1) % SLOTS;
        let d = self.init.device.clone();
        let size = (data.len() as u64).next_multiple_of(4);
        unsafe {
            // free: the copy out of this slot finished
            let at = self.slots[i].consumed_at;
            if at > 0 {
                d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[self.consumed]).values(&[at]), u64::MAX)?;
            }
            self.ensure(i, size)?;
            let (mapped, cmd, staging, landing) = {
                let s = &self.slots[i];
                (s.mapped, s.cmd, s.staging, s.landing)
            };
            std::ptr::copy_nonoverlapping(data.as_ptr(), mapped, data.len());
            if size > data.len() as u64 {
                std::ptr::write_bytes(mapped.add(data.len()), 0, (size - data.len() as u64) as usize);
            }
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            d.cmd_copy_buffer(cmd, staging, landing, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size }]);
            d.end_command_buffer(cmd)?;
            self.next_copied += 1;
            // GPU-side order after the previous use of the slot (its copy out finished)
            let at = self.slots[i].consumed_at;
            let (wait_sems, wait_values, wait_stages) = match at {
                0 => (vec![], vec![], vec![]),
                _ => (vec![self.consumed], vec![at], vec![vk::PipelineStageFlags::TRANSFER]),
            };
            let values = [self.next_copied];
            let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&wait_values)
                .signal_semaphore_values(&values);
            let cmds = [cmd];
            let sems = [self.copied];
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&sems)
                .push_next(&mut timeline);
            d.queue_submit(self.init.queue, &[submit], vk::Fence::null())?;
        }
        self.next_consumed += 1;
        self.slots[i].consumed_at = self.next_consumed;
        Ok(Pending {
            landing: self.slots[i].landing,
            size,
            copied: self.next_copied,
            consumed: self.next_consumed,
        })
    }
}

impl Drop for Uploader {
    fn drop(&mut self) {
        // process lifetime: never dropped in practice; nothing to release safely while the device may be gone
        let _ = self.pool;
    }
}
