//! GPU-ready BC7 mip cache. The codec owns compression; installation owns
//! device selection, cache validation and wgpu uploads.
use super::*;
use crate::materials::ImageAlpha;
use crate::constants::{TEXTURE_BLOCK_BYTES as BLOCK, TEXTURE_BLOCK_EDGE as EDGE};

struct Job {
    path: std::path::PathBuf,
    texture: wgpu::Texture,
    pixels: Vec<u8>,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
    bytes: usize,
    alpha: ImageAlpha,
}

struct Worker {
    tx: Option<std::sync::mpsc::Sender<Job>>,
    join: Option<std::thread::JoinHandle<Result<()>>>,
    waiting: std::sync::Arc<Waiting>,
}

/// Bytes of decoded pixels handed to the worker that are not on the GPU yet.
/// Decoding outruns compression, so an unbounded queue would hold every
/// texture of a scene uncompressed.
#[derive(Default)]
struct Waiting {
    bytes: std::sync::Mutex<usize>,
    changed: std::sync::Condvar,
}
impl Waiting {
    /// Wait for room. An image larger than the whole bound passes alone.
    fn add(&self, bytes: usize) {
        let mut waiting = self
            .changed
            .wait_while(self.bytes.lock().unwrap(), |waiting| {
                *waiting != 0
                    && *waiting + bytes > crate::constants::TEXTURE_PREPARATION_WAITING_BYTES
            })
            .unwrap();
        *waiting += bytes;
    }
    fn remove(&self, bytes: usize) {
        let mut waiting = self.bytes.lock().unwrap();
        *waiting = waiting.saturating_sub(bytes);
        self.changed.notify_all();
    }
}
/// A worker that ends for any reason, a panic included, frees whoever waits.
struct Release(std::sync::Arc<Waiting>);
impl Drop for Release {
    fn drop(&mut self) {
        self.0.remove(usize::MAX);
    }
}

/// Stream cold BC7 preparation through a fixed-size in-flight ring while
/// GPU work overlaps the rest of scene installation.
#[derive(Default)]
pub(crate) struct Preparation {
    worker: std::cell::RefCell<Option<Worker>>,
}
impl Preparation {
    pub(crate) fn finish(&self, r: &Renderer) -> Result<()> {
        if let Some(mut worker) = self.worker.borrow_mut().take() {
            drop(worker.tx.take());
            if let Some(join) = worker.join.take() {
                join.join()
                    .map_err(|panic| crate::failure::panicked("BC7 preparation worker", panic))??;
            }
        }
        r.errors.check()
    }
    #[allow(clippy::too_many_arguments)]
    fn push(
        &self,
        r: &Renderer,
        path: std::path::PathBuf,
        pixels: &mut Vec<u8>,
        w: u32,
        h: u32,
        levels: u32,
        format: wgpu::TextureFormat,
        bytes: usize,
        alpha: ImageAlpha,
    ) -> Result<wgpu::TextureView> {
        let mut slot = self.worker.borrow_mut();
        if slot.is_none() {
            let ctx = crate::gpu_bc7::Context::new(r)?;
            let (tx, rx) = std::sync::mpsc::channel::<Job>();
            let waiting = std::sync::Arc::new(Waiting::default());
            let release = Release(waiting.clone());
            let join = std::thread::spawn(move || -> Result<()> {
                let release = release;
                let mut scratch = crate::gpu_bc7::Scratch::default();
                let mut in_flight = std::collections::VecDeque::<(
                    std::path::PathBuf,
                    crate::gpu_bc7::Pending,
                )>::with_capacity(
                    crate::constants::TEXTURE_PREPARATION_IN_FLIGHT
                );
                while let Ok(job) = rx.recv() {
                    if in_flight.len() >= crate::constants::TEXTURE_PREPARATION_IN_FLIGHT {
                        let (path, oldest) = in_flight.pop_front().unwrap();
                        let (_, data) = oldest.finish(&ctx, &mut scratch)?;
                        let _ = disk_cache::write(&path, &data);
                    }
                    let waited = job.pixels.len();
                    let levels = if job.alpha.covers() {
                        use opacity_mips::Texels::*;
                        let texels = if job.format.is_srgb() { Srgb8 } else { Linear8 };
                        opacity_mips::levels(job.pixels, job.w, job.h, texels, job.alpha.cut())
                    } else {
                        vec![job.pixels]
                    };
                    let pending = scratch.submit(
                        &ctx,
                        job.texture,
                        levels,
                        job.w,
                        job.h,
                        job.format,
                        job.bytes,
                        job.alpha != ImageAlpha::Unused,
                    )?;
                    release.0.remove(waited);
                    in_flight.push_back((job.path, pending));
                }
                while let Some((path, pending)) = in_flight.pop_front() {
                    let (_, data) = pending.finish(&ctx, &mut scratch)?;
                    let _ = disk_cache::write(&path, &data);
                }
                drop(scratch);
                crate::gpu_memory::wait(&ctx.device, &ctx.queue, &ctx.errors, None)
            });
            *slot = Some(Worker {
                tx: Some(tx),
                join: Some(join),
                waiting,
            });
        }
        let texture = crate::gpu_bc7::texture(&r.device, w, h, levels, format);
        r.errors.check()?;
        let view = texture.create_view(&Default::default());
        let job = Job {
            path,
            texture,
            pixels: std::mem::take(pixels),
            w,
            h,
            format,
            bytes,
            alpha,
        };
        if let Some(worker) = slot.as_ref() {
            worker.waiting.add(job.pixels.len());
        }
        let send_failed = slot
            .as_ref()
            .and_then(|w| w.tx.as_ref())
            .is_none_or(|tx| tx.send(job).is_err());
        if send_failed {
            let mut worker = slot.take().unwrap();
            drop(worker.tx.take());
            if let Some(join) = worker.join.take() {
                join.join()
                    .map_err(|panic| crate::failure::panicked("BC7 preparation worker", panic))??;
            }
            bail!("BC7 preparation worker exited unexpectedly");
        }
        Ok(view)
    }
}
impl Drop for Preparation {
    fn drop(&mut self) {
        if let Some(mut worker) = self.worker.get_mut().take() {
            drop(worker.tx.take());
            if let Some(join) = worker.join.take() {
                let _ = join.join();
            }
        }
    }
}

pub(crate) struct Plan {
    // Retain the verified mapping with the exact plan. A different alpha
    // policy selects a different plan and drops this mapping with the old one.
    ahead: Option<disk_cache::MappedPayload>,
    path: std::path::PathBuf,
    w: u32,
    h: u32,
    levels: u32,
    format: wgpu::TextureFormat,
    expected: usize,
    alpha: ImageAlpha,
}

impl Plan {
    pub(crate) fn cached_size(&self) -> Option<usize> {
        self.path.is_file().then_some(self.expected)
    }

    fn read(&self) -> Option<disk_cache::MappedPayload> {
        disk_cache::read_mapped(&self.path).filter(|bytes| bytes.len() == self.expected)
    }

    pub(crate) fn read_ahead(&mut self) {
        self.ahead = self.read();
    }
}

/// What planning needs of a renderer, for threads that read images.
#[derive(Clone)]
pub(crate) struct Codec {
    cache: disk_cache::Store,
    /// Bytes of the largest texture this GPU compresses and samples; 0: none.
    largest: u64,
}

impl Codec {
    pub(crate) fn new(r: &Renderer) -> Self {
        let samples = r
            .device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        Self {
            cache: r.disk_cache.clone(),
            largest: if samples && r.gpu_result_cache().is_some() {
                crate::gpu_bc7::largest(r)
            } else {
                0
            },
        }
    }
    #[cfg(test)]
    pub(crate) fn none(cache: disk_cache::Store) -> Self {
        Self { cache, largest: 0 }
    }

    pub(crate) fn plan(
        &self,
        hash: blake3::Hash,
        srgb: bool,
        alpha: ImageAlpha,
        w: u32,
        h: u32,
    ) -> Option<Plan> {
        // wgpu requires block-aligned base dimensions. Preserve authored UVs and
        // filtering by retaining the RGBA path for other sizes and fallback texels.
        if alpha == ImageAlpha::Normal || w % EDGE != 0 || h % EDGE != 0 {
            return None;
        }
        let format = if srgb {
            wgpu::TextureFormat::Bc7RgbaUnormSrgb
        } else {
            wgpu::TextureFormat::Bc7RgbaUnorm
        };
        let levels = 32 - w.max(h).leading_zeros();
        let level_bytes = |mip: u32| {
            let mw = (w >> mip).max(1);
            let mh = (h >> mip).max(1);
            (mw.div_ceil(EDGE) * mh.div_ceil(EDGE) * BLOCK) as usize
        };
        let expected: usize = (0..levels).map(level_bytes).sum();
        if expected as u64 > self.largest {
            return None;
        }
        let mut key = blake3::Hasher::new();
        key.update(&[u8::from(alpha != ImageAlpha::Unused)]);
        if alpha.covers() {
            key.update(b"opacity-mips-v1");
        }
        if let Some(cut) = alpha.cut() {
            key.update(if cut.nearest { b"nearest" } else { b"cutout" });
            key.update(&cut.repeat.map(u8::from));
            key.update(&cut.threshold.to_bits().to_le_bytes());
        }
        key.update(hash.as_bytes());
        key.update(format!("{format:?}").as_bytes());
        key.update(&w.to_le_bytes());
        key.update(&h.to_le_bytes());
        let path = self.cache.path("compressed-texture", 4, key.finalize());
        Some(Plan {
            ahead: None,
            path,
            w,
            h,
            levels,
            format,
            expected,
            alpha,
        })
    }
}

pub(crate) fn load_cached(r: &Renderer, plan: &Plan) -> Option<wgpu::TextureView> {
    if let Some(cached) = &plan.ahead {
        return Some(upload_cached(r, plan, cached));
    }
    Some(upload_cached(r, plan, &plan.read()?))
}

pub(crate) fn encode_and_store(
    r: &Renderer,
    preparation: &Preparation,
    plan: Plan,
    pixels: &mut Vec<u8>,
) -> Result<wgpu::TextureView> {
    preparation.push(
        r,
        plan.path,
        pixels,
        plan.w,
        plan.h,
        plan.levels,
        plan.format,
        plan.expected,
        plan.alpha,
    )
}

fn upload_cached(r: &Renderer, plan: &Plan, data: &[u8]) -> wgpu::TextureView {
    let texture = crate::gpu_memory::texture(
        &r.device,
        &wgpu::TextureDescriptor {
            label: Some("cached compressed material mips"),
            size: extent(plan.w, plan.h),
            mip_level_count: plan.levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: plan.format,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
    );
    upload_mips(&r.uploads, &texture, data, plan.w, plan.h, plan.levels);
    texture.create_view(&Default::default())
}

/// Correct alpha edges with the default SIMD search. Fully transparent and
/// opaque blocks stay on the GPU; no second cache or texture representation.
pub(crate) fn refine_bc7_alpha_level(input: &[u8], w: u32, h: u32, encoded: &mut [u8]) -> bool {
    if input.chunks_exact(4).all(|p| p[3] == input[3]) {
        return false;
    }
    let (pw, ph) = (w.div_ceil(EDGE) * EDGE, h.div_ceil(EDGE) * EDGE);
    let mut changed = false;
    let mut texels = Vec::new();
    let mut indices = Vec::new();
    for by in 0..ph / EDGE {
        for bx in 0..pw / EDGE {
            let at = |x: u32, y: u32| ((y.min(h - 1) * w + x.min(w - 1)) * 4) as usize;
            let base = at(bx * EDGE, by * EDGE);
            let alpha = input[base + 3];
            let varying = (0..EDGE)
                .any(|y| (0..EDGE).any(|x| input[at(bx * EDGE + x, by * EDGE + y) + 3] != alpha));
            if varying {
                indices.push((by * (pw / EDGE) + bx) as usize);
                for y in 0..EDGE {
                    for x in 0..EDGE {
                        let source = at(bx * EDGE + x, by * EDGE + y);
                        texels.extend_from_slice(&input[source..source + 4]);
                    }
                }
            }
        }
    }
    // Lay the gathered blocks side by side so the SIMD lanes stay full.
    if !indices.is_empty() {
        changed = true;
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(
                indices
                    .len()
                    .div_ceil(crate::constants::TEXTURE_BC7_ALPHA_BLOCKS_PER_WORKER),
            );
        let blocks_per_worker = indices.len().div_ceil(workers);
        let encode = |texels: &[u8]| {
            let count = texels.len() / (EDGE * EDGE * 4) as usize;
            let mut packed = Vec::with_capacity(texels.len());
            for y in 0..EDGE as usize {
                for block in texels.chunks_exact((EDGE * EDGE * 4) as usize) {
                    packed.extend_from_slice(
                        &block[y * EDGE as usize * 4..(y + 1) * EDGE as usize * 4],
                    );
                }
            }
            intel_tex_2::bc7::compress_blocks(
                &intel_tex_2::bc7::alpha_very_fast_settings(),
                &intel_tex_2::RgbaSurface {
                    data: &packed,
                    width: count as u32 * EDGE,
                    height: EDGE,
                    stride: count as u32 * EDGE * 4,
                },
            )
        };
        let blocks = if workers == 1 {
            encode(&texels)
        } else {
            std::thread::scope(|scope| {
                let handles: Vec<_> = texels
                    .chunks(blocks_per_worker * (EDGE * EDGE * 4) as usize)
                    .map(|chunk| scope.spawn(move || encode(chunk)))
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|handle| handle.join().expect("BC7 alpha encoder panicked"))
                    .collect::<Vec<_>>()
            })
        };
        for (i, block) in indices.into_iter().zip(blocks.chunks_exact(BLOCK as usize)) {
            let dst = i * BLOCK as usize;
            encoded[dst..dst + BLOCK as usize].copy_from_slice(block);
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_refinement_matches_default_blocks_and_preserves_others() {
        for (w, h) in [(4, 4), (12, 28), (64, 32), (512, 256)] {
            let pixels: Vec<u8> = (0..h)
                .flat_map(|y| {
                    (0..w).flat_map(move |x| {
                        [
                            (x * 17 + y * 13) as u8,
                            (x * 3 + y * 29) as u8,
                            (x * 7 + y * 11) as u8,
                            if x < 4 { 255 } else { ((x + y) * 23) as u8 },
                        ]
                    })
                })
                .collect();
            let full = intel_tex_2::bc7::compress_blocks(
                &intel_tex_2::bc7::alpha_very_fast_settings(),
                &intel_tex_2::RgbaSurface {
                    data: &pixels,
                    width: w,
                    height: h,
                    stride: w * 4,
                },
            );
            let mut refined = vec![0; full.len()];
            refine_bc7_alpha_level(&pixels, w, h, &mut refined);
            for by in 0..h / EDGE {
                for bx in 0..w / EDGE {
                    let alpha = |x: u32, y: u32| {
                        pixels[(((by * EDGE + y) * w + bx * EDGE + x) * 4 + 3) as usize]
                    };
                    let varying = (0..EDGE).any(|y| (0..EDGE).any(|x| alpha(x, y) != alpha(0, 0)));
                    let at = ((by * (w / EDGE) + bx) * BLOCK) as usize;
                    let block = at..at + BLOCK as usize;
                    if varying {
                        assert_eq!(refined[block.clone()], full[block], "{w}x{h}");
                    } else {
                        assert_eq!(refined[block], [0; BLOCK as usize]);
                    }
                }
            }
        }
    }

    #[test]
    fn alpha_refinement_clamps_partial_blocks() {
        for (w, h) in [(3u32, 7u32), (7, 3), (1, 7), (7, 1)] {
            let pixels: Vec<_> = (0..w * h)
                .flat_map(|i| [i as u8, (i * 7) as u8, 123, (i * 19) as u8])
                .collect();
            let (pw, ph) = (w.div_ceil(EDGE) * EDGE, h.div_ceil(EDGE) * EDGE);
            let mut padded = Vec::new();
            for y in 0..ph {
                for x in 0..pw {
                    let at = ((y.min(h - 1) * w + x.min(w - 1)) * 4) as usize;
                    padded.extend_from_slice(&pixels[at..at + 4]);
                }
            }
            let expected = intel_tex_2::bc7::compress_blocks(
                &intel_tex_2::bc7::alpha_very_fast_settings(),
                &intel_tex_2::RgbaSurface {
                    data: &padded,
                    width: pw,
                    height: ph,
                    stride: pw * 4,
                },
            );
            let mut actual = vec![0; expected.len()];
            assert!(refine_bc7_alpha_level(&pixels, w, h, &mut actual));
            assert_eq!(actual, expected);
        }
    }

    /// A queue of decoded pixels stays within its bound, lets a larger image
    /// through alone, and frees whoever waits when the worker ends.
    #[test]
    fn waiting_pixels_are_bounded() {
        let bound = crate::constants::TEXTURE_PREPARATION_WAITING_BYTES;
        let waiting = std::sync::Arc::new(Waiting::default());
        waiting.add(bound + 1);
        let blocked = |bytes| {
            let waiting = waiting.clone();
            std::thread::spawn(move || waiting.add(bytes))
        };
        let next = blocked(bound / 2);
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(!next.is_finished());
        waiting.remove(bound + 1);
        next.join().unwrap();
        waiting.add(bound / 2);
        let last = blocked(bound);
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(!last.is_finished());
        drop(Release(waiting.clone()));
        last.join().unwrap();
    }
}

pub(crate) fn upload_mips(
    uploads: &crate::upload::Uploads,
    texture: &wgpu::Texture,
    data: &[u8],
    w: u32,
    h: u32,
    levels: u32,
) {
    let mut offset = 0;
    for mip in 0..levels {
        let mw = (w >> mip).max(1).div_ceil(EDGE) * EDGE;
        let mh = (h >> mip).max(1).div_ceil(EDGE) * EDGE;
        let length = (mw / EDGE * (mh / EDGE) * BLOCK) as usize;
        uploads.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data[offset..offset + length],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(mw / EDGE * BLOCK),
                rows_per_image: None,
            },
            extent(mw, mh),
        );
        offset += length;
    }
}

#[cfg(test)]
#[path = "compressed_textures_tests.rs"]
mod gpu_tests;
