use super::*;

/// Exercise endpoint parity with solid, correlated, and unrelated RGB values.
/// A mixed image keeps opaque blocks next to nonconstant-alpha blocks.
pub(crate) fn opacity_pixels(w: u32, h: u32, seed: u32, mixed: bool) -> Vec<u8> {
    let mut state = seed + 1;
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = ((x + y * 4) * 13 + seed * 29) as u8;
            let rgb = match (x / 4 + y / 4 + seed) % 3 {
                0 => [v, v.wrapping_add(16), v.wrapping_add(32)],
                1 => [state as u8, (state >> 8) as u8, (state >> 16) as u8],
                _ => [seed as u8 * 2, 180, 156],
            };
            [
                rgb[0],
                rgb[1],
                rgb[2],
                if mixed && x >= w / 2 { v } else { 255 },
            ]
        })
        .collect()
}

pub(crate) fn assert_opaque_blocks(input: &[u8], w: u32, h: u32, data: &[u8]) -> usize {
    let mut checked = 0;
    for by in 0..h.div_ceil(4) {
        for bx in 0..w.div_ceil(4) {
            let opaque = (0..4).all(|y| {
                (0..4).all(|x| {
                    input
                        [(((by * 4 + y).min(h - 1) * w + (bx * 4 + x).min(w - 1)) * 4 + 3) as usize]
                        == 255
                })
            });
            if !opaque {
                continue;
            }
            let at = ((by * w.div_ceil(4) + bx) * 16) as usize;
            let mut decoded = [0; 16];
            texture2ddecoder::decode_bc7_block(&data[at..at + 16], &mut decoded);
            for (i, pixel) in decoded.into_iter().enumerate() {
                assert_eq!(
                    pixel >> 24,
                    255,
                    "{w}x{h}, block=({bx},{by}), texel={i}, bytes={:02x?}",
                    &data[at..at + 16]
                );
            }
            checked += 1;
        }
    }
    checked
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn opaque_alpha_gpu_codecs_and_mips() -> Result<()> {
    let r = crate::test_renderer()?;
    let bc = r
        .device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
    if !bc {
        return Ok(());
    }
    let ctx = crate::gpu_bc7::Context::new(&r)?;
    let mut scratch = crate::gpu_bc7::Scratch::default();
    let mut checked = 0;
    for (w, h) in [(4u32, 4u32), (12, 28), (64, 32)] {
        for seed in 0..8 {
            for mixed in [false, true] {
                let pixels = opacity_pixels(w, h, seed, mixed);
                for srgb in [false, true] {
                    let levels = 32 - w.max(h).leading_zeros();
                    let bytes = (0..levels)
                        .map(|m| (w >> m).max(1).div_ceil(4) * (h >> m).max(1).div_ceil(4) * 16)
                        .sum::<u32>() as usize;
                    let format = if srgb {
                        wgpu::TextureFormat::Bc7RgbaUnormSrgb
                    } else {
                        wgpu::TextureFormat::Bc7RgbaUnorm
                    };
                    let tex = crate::gpu_bc7::texture(&r.device, w, h, levels, format);
                    let (_, encoded) = scratch
                        .submit(&ctx, tex, vec![pixels.clone()], w, h, format, bytes, true)?
                        .finish(&ctx, &mut scratch)?;
                    checked += assert_opaque_blocks(&pixels, w, h, &encoded);
                    // An opaque image stays opaque at every size.
                    if !mixed {
                        let mut offset = 0;
                        for mip in 0..levels {
                            let (mw, mh) = ((w >> mip).max(1), (h >> mip).max(1));
                            let length = (mw.div_ceil(4) * mh.div_ceil(4) * 16) as usize;
                            checked += assert_opaque_blocks(
                                &[255; 4].repeat((mw * mh) as usize),
                                mw,
                                mh,
                                &encoded[offset..offset + length],
                            );
                            offset += length;
                        }
                        assert_eq!(offset, encoded.len());
                    }
                }
            }
        }
    }
    assert!(checked > 1000);
    eprintln!(
        "exact alpha 255: {checked} opaque blocks, GPU BC7, linear/sRGB and mips; adapter={:?}",
        r.adapter_info
    );
    Ok(())
}

/// Twelve columns, four white, four black, four white, shrink to 6, 3 and 1 texel. The last
/// step covers three texels: it must average them all, or distant stripes vanish.
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn last_mip_averages_odd_sizes() -> Result<()> {
    let r = crate::test_renderer()?;
    if !r
        .device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    {
        return Ok(());
    }
    let ctx = crate::gpu_bc7::Context::new(&r)?;
    let mut scratch = crate::gpu_bc7::Scratch::default();
    for vertical in [false, true] {
        let (w, h) = if vertical { (4u32, 12u32) } else { (12, 4) };
        let pixels: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let along = if vertical { i / w } else { i % w };
                let v = if along / 4 == 1 { 0 } else { 255 };
                [v, v, v, 255]
            })
            .collect();
        let format = wgpu::TextureFormat::Bc7RgbaUnorm;
        let bytes = [(12u32, 4u32), (6, 2), (3, 1), (1, 1)]
            .map(|(long, short)| long.div_ceil(4) * short.div_ceil(4) * 16)
            .iter()
            .sum::<u32>() as usize;
        let texture = crate::gpu_bc7::texture(&r.device, w, h, 4, format);
        let (_, encoded) = scratch
            .submit(&ctx, texture, vec![pixels], w, h, format, bytes, true)?
            .finish(&ctx, &mut scratch)?;
        let mut decoded = [0; 16];
        texture2ddecoder::decode_bc7_block(&encoded[encoded.len() - 16..], &mut decoded);
        let [_, green, _, alpha] = decoded[0].to_le_bytes();
        assert!((169..=171).contains(&green), "two thirds of white, got {green}");
        assert_eq!(alpha, 255);
    }
    Ok(())
}

/// Every GPU that samples BC7 compresses, whatever its processor and the image's size.
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn every_size_is_compressed() -> Result<()> {
    let r = crate::test_renderer()?;
    let bc = r
        .device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
    let limits = r.device.limits();
    let largest = limits.max_texture_dimension_2d;
    eprintln!(
        "{:?} {}: BC {bc}, largest texture {largest}, buffer {}, storage binding {}",
        r.adapter_info.backend,
        r.adapter_info.name,
        limits.max_buffer_size,
        limits.max_storage_buffer_binding_size
    );
    for size in [4, 1024, 8192, 16384, largest] {
        let plan = Codec::new(&r).plan(blake3::hash(b"image"), true, ImageAlpha::Data, size, size);
        let software = r.adapter_info.device_type == wgpu::DeviceType::Cpu;
        assert_eq!(plan.is_some(), bc && !software, "{size} texels");
    }
    Ok(())
}

#[test]
fn read_ahead_keeps_verified_mips_across_eviction() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let codec = Codec {
        cache: disk_cache::Store::for_test(dir.path().to_owned()),
        largest: u64::MAX,
    };
    let mut plan = codec.plan(blake3::hash(b"test"), false, ImageAlpha::Data, 8, 8).unwrap();
    disk_cache::write(&plan.path, b"short")?;
    plan.read_ahead();
    assert!(plan.ahead.is_none());
    let bytes = vec![42; plan.expected];
    disk_cache::write(&plan.path, &bytes)?;
    assert_eq!(plan.cached_size(), Some(bytes.len()));
    plan.read_ahead();
    std::fs::remove_file(&plan.path)?;
    assert_eq!(plan.ahead.as_deref(), Some(bytes.as_slice()));
    Ok(())
}

#[test]
fn validation_cannot_cache_gpu_results() -> anyhow::Result<()> {
    for shaders in [false, true] {
        let r = pollster::block_on(Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Check { shaders }),
        ))?;
        assert!(r.gpu_result_cache().is_none());
        assert!(Codec::new(&r)
            .plan(blake3::hash(b"image"), true, ImageAlpha::Data, 128, 128)
            .is_none());
    }
    Ok(())
}
