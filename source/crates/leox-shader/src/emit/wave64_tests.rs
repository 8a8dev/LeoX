//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    lowered_on(native, p, wide, 32)
}

/// [`lowered`] for a host whose waves have at most `host_wave` lanes.
fn lowered_on(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    lowered_counted(native, p, wide, host_wave, false)
}

fn lowered_counted(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
    counted: bool,
) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower_counted(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    }, counted);
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    })
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

/// "Some lane is left" of a mask operation as a number: an upscaler's programs wait for
/// other groups in a loop that ends when every lane saw its flag, or after enough rounds:
/// both tests become -1 or 0 and SCC of `timeout | ~waiting` ends it.
#[test]
fn some_lane_of_a_mask_is_a_number_the_whole_wave_agrees_on() {
    let native = native(&[
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
        0x8792_7E6A, // s_and_b64 s[18:19], vcc, exec
        0x8592_80C1, // s_cselect_b64 s[18:19], -1, 0
        0xBF09_8501, // s_cmp_ge_u32 s1, 5
        0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
        0x8B92_1214, // s_orn2_b64 s[18:19], s[20:21], s[18:19]
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0x7E04_0206, // v_mov_b32 v2, s6
        0xE070_0000,
        0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    // (lane s0 waits, if there is one; s1 rounds)
    for (wait, rounds, done) in [(0, 0, 0), (37, 4, 0), (63, 4, 0), (64, 0, 1), (37, 5, 1), (64, 9, 1)] {
        let Some(out) = dispatched(&shader, &[wait, rounds]) else {
            return;
        };
        assert_eq!(out, done, "lane {wait} after {rounds} rounds");
    }
}

/// `native` for a host of 64-lane waves.
fn on_64_lanes(native: &NativeProgram, p: &ir::Program) -> HostShader {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    assert_eq!(lowered.wave_size, Some(64));
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// Dword 0 of the UAV after `shader` ran with root constants `constants`; none without a
/// device that takes it.
fn dispatched(shader: &HostShader, constants: &[u32]) -> Option<u32> {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 64?): {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = constants.get(u.dword as usize).copied().unwrap_or(0);
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// The same sum inside `if (t >= s0) { ... }` on a host of 64-lane waves: the lanes below s0
/// are elsewhere, and count as +0 in the console's tree.
#[test]
fn a_sum_of_halves_where_not_every_lane_runs_on_a_wave_of_64() {
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    let wide = |h: u16| match h {
        0 => 0.0,
        h => f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13),
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    for from in [0u32, 1, 5, 31, 32, 37, 63] {
        let mut tree: Vec<u16> = (0..64u16).map(|t| if u32::from(t) < from { 0 } else { 0x3C00 + 37 * t }).collect();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| narrow(wide(c[0]) + wide(c[1]))).collect();
        }
        let Some(out) = dispatched(&shader, &[from]) else {
            return;
        };
        assert_eq!(out, u32::from(tree[0]), "lanes from {from}");
    }
}

/// The console's 16-bit wave sum where the lanes at or past s0 have left the program (a
/// thread past the end of the data): on the console they add +0, and after each step of the
/// tree they hold their run's partial sum all the same. On a host of 64-lane waves (AMD) the
/// lanes that are here read each partner run's sum from a lane of it that is here.
#[test]
fn a_sum_of_halves_where_lanes_have_left_is_the_consoles_tree_bit_for_bit() {
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0, // s_cbranch_execz to the end (filled in below)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // past every word after it, to the program's end
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = false;
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let terms: Vec<u16> = (0..64u32)
            .map(|t| if t < stay { (0x3C00 + 37 * t) as u16 } else { 0 })
            .collect();
        let mut tree = terms.clone();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0]) else {
            return;
        };
        ran = true;
        // (the high half is lane 0's term's: zero)
        assert_eq!(got, u32::from(tree[0]), "{stay} lanes stay: got {got:#x}, the console's tree {:#x}", tree[0]);
    }
    if ran {
        eprintln!("ran on the hardware device: the console's tree with lanes gone, in every case");
    }
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `LEOX_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// A dispatch counted in threads: of the last group only the lanes below the
/// count store (after bc3cd4b0).
#[test]
fn the_lanes_past_a_count_of_threads_do_not_run() {
    // Each lane that runs adds 1 to counter[local x].
    let native = native(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7e04_0281, // v_mov_b32 v2, 1
        0xe0c8_1000, 0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let shader = lowered_counted(&native, &p, &HashSet::new(), 64, true).unwrap();
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .unwrap();
    assert_eq!((limit.slot, limit.dword), (0, 64));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    for count in [0u32, 1, 7, 63, 64, 65, 74, 77, 127, 128] {
        let mut constants = vec![0; shader.user_data_dwords() as usize];
        constants[limit.index as usize] = count;
        let result = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(68)],
                samplers: &[],
                groups: [2, 1, 1],
            })
            .unwrap();
        let active = if count == 0 { 128 } else { count };
        for (i, &word) in result[0].iter().enumerate().take(64) {
            let i = i as u32;
            assert_eq!(word, u32::from(i < active) + u32::from(i + 64 < active), "count {count}, word {i}");
        }
    }
}

/// The wave size a lowering of `native` at a host of 32-lane waves asks for, and the shader.
fn lowered_with_wave(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
) -> (Option<u32>, HostShader) {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    (lowered.wave_size, shader)
}

/// Two console waves in a group of 128 threads, each run as two host waves of 32. Lane t goes
/// round a per-lane loop (t >> 4) + 1 times: it writes its sum to LDS and adds that of lane
/// t ^ 63 (in the other host wave of its console wave) with no barrier between, as one console
/// wave may; after the loop every lane adds lane 63's sum (`v_readlane_b32`). The loop's back
/// edge is taken as the console takes it, by each console wave as a whole, and the two console
/// waves go round 4 and 8 times: their host waves meet per console wave
/// ([`lower::with_pair_meetings`]). A group barrier in the loop would wait for the threads of
/// the console wave that left it (`CS_DefragHeap_ComputeRelocations`, groups of 128, whose
/// console waves walk a heap each its own way).
#[test]
fn console_waves_of_one_group_meet_on_their_own_in_loops_of_their_own() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0: this lane's LDS dword
        0x3A06_00BF, // v_xor_b32 v3, 63, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3: the partner lane's (other half, same wave)
        0x4A04_0000, // v_add_nc_u32 v2, s0, v0: the sum starts at s0 + t
        0x2C0E_0084, // v_lshrrev_b32 v7, 4, v0
        0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7: rounds (t >> 4) + 1
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0xD834_0000,
        0x0000_0201, // loop: ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0902, // v_add_nc_u32 v2, v2, v4
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5: the lanes with rounds left
        0xBF89_FFF7, // s_cbranch_execnz loop
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xD760_0007,
        0x0001_7F02, // v_readlane_b32 s7, v2, 63
        0x4A04_0407, // v_add_nc_u32 v2, s7, v2
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let back = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
        .expect("the back edge");
    // per lane, the loop's LDS write and read stand where not every lane runs: still 64 lanes,
    // and the lowering names the loop
    lower::take_needs();
    let (wave, _) = lower::with_pair_meetings(|| lowered_with_wave(&native, &p, &HashSet::new()));
    assert_eq!(wave, Some(64));
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::with_pair_meetings(|| lower::branches_around(&st, &needs)), Some(vec![back]));
    // the back edge taken per console wave: waves of 32, meeting per console wave
    let wide = HashSet::from([back]);
    let (wave, shader) = lower::with_pair_meetings(|| lowered_with_wave(&native, &p, &wide));
    assert_eq!(wave, Some(32));
    assert!(lower::take_needs().is_empty());
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console: each wave's lanes in step, writes before reads
    let console = |s0: u32| {
        let mut out = [0u32; 128];
        let mut lds = [0u32; 128];
        for w in 0..2u32 {
            let lanes = 64 * w..64 * w + 64;
            let mut sum: Vec<u32> = lanes.clone().map(|t| s0.wrapping_add(t)).collect();
            for round in 0..8 {
                let on: Vec<u32> = lanes.clone().filter(|t| round < (t >> 4) + 1).collect();
                if on.is_empty() {
                    break;
                }
                for &t in &on {
                    lds[t as usize] = sum[(t - 64 * w) as usize];
                }
                for &t in &on {
                    let k = (t - 64 * w) as usize;
                    sum[k] = sum[k].wrapping_add(lds[(t ^ 63) as usize]);
                }
            }
            let last = sum[63];
            for t in lanes {
                out[t as usize] = sum[(t - 64 * w) as usize].wrapping_add(last);
            }
        }
        out
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program: {e}; not run");
            return;
        }
    };
    for s0 in [0u32, 1000, 0xFFFF_FF00] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = s0;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(128)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let want = console(s0);
        assert_eq!(&out[0][..128], &want[..], "s0 = {s0:#x}");
    }
    eprintln!("ran on the hardware device: both console waves' loops, as the console runs them");
}

/// Runs `shader` (one 64-thread group, one raw UAV of `out_dwords` dwords, root constant `s0`)
/// on both the hardware SM 6.6 device (when waves are 32) and WARP, returning `(label, words)`.
fn run_group64_on_hosts(shader: &HostShader, s0: u32, out_dwords: u32) -> Vec<(&'static str, Vec<u32>)> {
    let mut ran = Vec::new();
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("{label} device rejected compute pipeline (WaveSize(32)?): {e}; skipped");
                continue;
            }
        };
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = s0;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(out_dwords)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        ran.push((label, out[0][..out_dwords as usize].to_vec()));
    }
    ran
}

/// One 64-thread console wave on a 32-lane host: half-wave 0 (lanes 0..31) runs 2 rounds of a
/// per-lane loop while half-wave 1 (lanes 32..63) runs 4 rounds, writing each lane's LDS dword
/// and reading partner `t ^ 63` in the other half without a barrier. Tested for both a 1-block
/// loop (`head == latch`) and a 2-block loop (`head -> latch`, write in `head`, read in `latch`,
/// where treating `latch` as all-lane previously inserted deadlocking group barriers inside the
/// divergent loop). Un-widened lowering must keep `wave == 64` and name `latch`; widened lowering
/// must emit `wave == 32`, validate, and match the console on hardware and WARP.
#[test]
fn one_console_wave_divergent_loop_lds_widens_for_one_and_two_block_loops() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    for two_blocks in [false, true] {
        let mut words = vec![
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0x3A06_00BF, // v_xor_b32 v3, 63, v0
            0x3406_0682, // v_lshlrev_b32 v3, 2, v3
            0x4A04_0000, // v_add_nc_u32 v2, s0, v0
            0x2C0E_0085, // v_lshrrev_b32 v7, 5, v0: 0 (lanes 0..31), 1 (lanes 32..63)
            0x340E_0E81, // v_lshlrev_b32 v7, 1, v7: 0 or 2
            0x4A0E_0E82, // v_add_nc_u32 v7, 2, v7: 2 rounds vs 4 rounds
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xBE8E_047E, // s_mov_b64 s[14:15], exec
        ];
        let head_word = words.len();
        words.extend_from_slice(&[
            0xD834_0000,
            0x0000_0201, // ds_write_b32 v1, v2
        ]);
        if two_blocks {
            words.extend_from_slice(&[
                0xBF82_0001, // s_branch +1 (splits head -> latch)
                0xBF80_0000, // s_nop 0
            ]);
        }
        words.extend_from_slice(&[
            0xD8D8_0000,
            0x0400_0003, // ds_read_b32 v4, v3
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x4A04_0902, // v_add_nc_u32 v2, v2, v4
            0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
            0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5
        ]);
        let back_off = -((words.len() + 1 - head_word) as i16) as u16 as u32;
        words.push(0xBF89_0000 | back_off); // s_cbranch_execnz head_word
        words.extend_from_slice(&[
            0xBEFE_040E, // s_mov_b64 exec, s[14:15]
            0xE070_1000,
            0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        ]);
        let mut native = native_of(&words, true, 64);
        if let StageIo::Cs(cs) = &mut native.io {
            cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
        }
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let write_blk = (0..p.blocks.len())
            .find(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "ds_write_b32"))
            .expect("write block");
        let latch = (0..p.blocks.len())
            .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
            .expect("latch block");
        assert_eq!(write_blk != latch, two_blocks);

        lower::take_needs();
        let (wave, _) = lowered_with_wave(&native, &p, &HashSet::new());
        assert_eq!(wave, Some(64), "two_blocks={two_blocks}: un-widened loop must not split at wave32");
        let needs = lower::take_needs();
        let st = structure::structure(&p).expect("structure");
        assert_eq!(lower::branches_around(&st, &needs), Some(vec![latch]));

        let wide = HashSet::from([latch]);
        let (wave, shader) = lowered_with_wave(&native, &p, &wide);
        assert_eq!(wave, Some(32));
        assert!(lower::take_needs().is_empty());
        if let Some(v) = &mut validator {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }

        let console = |s0: u32| {
            let mut sum: Vec<u32> = (0..64u32).map(|t| s0.wrapping_add(t)).collect();
            let mut lds = [0u32; 64];
            for round in 0..4u32 {
                let on: Vec<usize> = (0..64usize)
                    .filter(|&t| round < if t < 32 { 2 } else { 4 })
                    .collect();
                for &t in &on {
                    lds[t] = sum[t];
                }
                for &t in &on {
                    sum[t] = sum[t].wrapping_add(lds[t ^ 63]);
                }
            }
            sum
        };
        for s0 in [0u32, 37, 0xFFFF_FE00] {
            let want = console(s0);
            let ran = run_group64_on_hosts(&shader, s0, 64);
            if ran.is_empty() {
                eprintln!("no SM 6.6 hardware device; skipped");
                return;
            }
            for (label, got) in ran {
                assert_eq!(got, want, "{label}, two_blocks={two_blocks}, s0={s0:#x}");
                if s0 == 0 {
                    eprintln!("ran divergent LDS loop (two_blocks={two_blocks}) on {label}");
                }
            }
        }
    }
}

/// One 64-thread console wave on a 32-lane host: half-wave 0 (lanes 0..31) runs 2 rounds while
/// half-wave 1 (lanes 32..63) runs 4 rounds of a loop containing cross-half wave reduction
/// (`WAVE_OR_V7_TO_S7`), cross-half `v_readfirstlane_b32`, or cross-half 64-bit wave ballot
/// (`s_bcnt1_i32_b64 exec`), in both 1-block (`head == latch`) and 2-block (`head -> latch`)
/// forms. Un-widened lowering must refuse and name `latch`; widened lowering must validate and
/// produce exact 64-lane results on hardware (including rounds 2..3 where only half 1 is active).
#[test]
fn one_console_wave_divergent_loop_wave_ops_widen_for_one_and_two_block_loops() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    for two_blocks in [false, true] {
        for kind in ["reduction", "firstlane", "ballot"] {
            let mut words = vec![
                0x3406_0082, // v_lshlrev_b32 v3, 2, v0: byte offset 4 * t
                0x7E08_0280, // v_mov_b32 v4, 0: accumulator
                0x7E0A_0280, // v_mov_b32 v5, 0: round counter
                0x2C0C_0085, // v_lshrrev_b32 v6, 5, v0: 0 or 1
                0x340C_0C81, // v_lshlrev_b32 v6, 1, v6: 0 or 2
                0x4A0C_0C82, // v_add_nc_u32 v6, 2, v6: 2 rounds (half 0) vs 4 rounds (half 1)
                0x7E10_0281, // v_mov_b32 v8, 1
            ];
            if kind == "firstlane" {
                // Make the shader cross 32-lane halves so `v_readfirstlane_b32` exchanges halves.
                words.extend_from_slice(&[
                    0xD765_000A,
                    0x0001_007E, // v_mbcnt_lo_u32_b32 v10, exec_lo, 0
                ]);
            }
            words.push(0xBE8E_047E); // s_mov_b64 s[14:15], exec
            let head_word = words.len();
            words.extend_from_slice(&[
                0x2C0E_0081, // v_lshrrev_b32 v7, 1, v0
                0x340E_1107, // v_lshlrev_b32 v7, v7, v8: 1 << (t >> 1)
            ]);
            if two_blocks {
                words.extend_from_slice(&[
                    0xBF82_0001, // s_branch +1 (splits head -> latch)
                    0xBF80_0000, // s_nop 0
                ]);
            }
            words.push(0x3408_0881); // v_lshlrev_b32 v4, 1, v4
            match kind {
                "reduction" => {
                    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
                    words.push(0x3A08_0807); // v_xor_b32 v4, s7, v4
                }
                "firstlane" => {
                    words.extend_from_slice(&[
                        0x4A12_00FF,
                        100,         // v_add_nc_u32 v9, 100, v0
                        0x7E0C_0509, // v_readfirstlane_b32 s6, v9
                        0x4A08_0806, // v_add_nc_u32 v4, s6, v4
                    ]);
                }
                "ballot" => {
                    words.extend_from_slice(&[
                        0xBE87_107E, // s_bcnt1_i32_b64 s7, exec
                        0x4A08_0807, // v_add_nc_u32 v4, s7, v4
                    ]);
                }
                _ => unreachable!(),
            }
            words.extend_from_slice(&[
                0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
                0x7DA8_0B06, // v_cmpx_gt_u32 exec, v6, v5
            ]);
            let back_off = -((words.len() + 1 - head_word) as i16) as u16 as u32;
            words.push(0xBF89_0000 | back_off); // s_cbranch_execnz head_word
            words.extend_from_slice(&[
                0xBEFE_040E, // s_mov_b64 exec, s[14:15]
                0xE070_1000,
                0x8002_0403, // buffer_store_dword v4, v3, s[8:11], 0 offen
            ]);
            let native = native_of(&words, true, 64);
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let latch = (0..p.blocks.len())
                .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
                .expect("latch block");

            lower::take_needs();
            let per_lane = lowered(&native, &p, &HashSet::new());
            let want_err = match kind {
                "reduction" => "a wave reduction where not every lane runs",
                "firstlane" => "a first-lane read where not every lane runs",
                "ballot" => lower::DIVERGENT_MASK_EXCHANGE,
                _ => unreachable!(),
            };
            assert!(
                matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == want_err),
                "two_blocks={two_blocks}, kind={kind}: {:?}",
                per_lane.err()
            );
            let needs = lower::take_needs();
            let st = structure::structure(&p).expect("structure");
            assert_eq!(lower::branches_around(&st, &needs), Some(vec![latch]));

            let shader = lowered(&native, &p, &HashSet::from([latch])).expect("widened lower");
            if let Some(v) = &mut validator {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }

            let mut want = vec![0u32; 64];
            for round in 0..4u32 {
                let first_lane = if round < 2 { 100u32 } else { 132u32 };
                let wave_or = if round < 2 { u32::MAX } else { 0xFFFF_0000 };
                let active = if round < 2 { 64u32 } else { 32u32 };
                for (t, acc) in want.iter_mut().enumerate() {
                    if round < if t < 32 { 2 } else { 4 } {
                        *acc = match kind {
                            "reduction" => acc.wrapping_shl(1) ^ wave_or,
                            "firstlane" => acc.wrapping_shl(1).wrapping_add(first_lane),
                            "ballot" => acc.wrapping_shl(1).wrapping_add(active),
                            _ => unreachable!(),
                        };
                    }
                }
            }
            let ran = run_group64_on_hosts(&shader, 0, 64);
            if ran.is_empty() {
                eprintln!("no SM 6.6 hardware device; skipped");
                return;
            }
            for (label, got) in ran {
                assert_eq!(got, want, "{label}, two_blocks={two_blocks}, kind={kind}");
                eprintln!(
                    "ran divergent wave-op loop (two_blocks={two_blocks}, kind={kind}) on {label}"
                );
            }
        }
    }
}

/// `CS_SortRayTiles`-style looped LDS atomics (`ds_add_rtn_u32` and `ds_add_u32`) after an
/// `s_barrier` in a 64-thread Wave64 shader with divergent iteration counts across halves and
/// lanes that skip the loop completely (`t >= s0`), for both 1-block and 2-block loops: lowers
/// directly to `wave == 32` without widening, emits fence-only `dx.op.barrier` (`mode == 8`)
/// inside the loop, validates, and produces exact reservations and totals on hardware and WARP.
#[test]
fn cs_sort_ray_tiles_divergent_loop_atomics_stay_wave32_with_fence_only() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    for two_blocks in [false, true] {
        let mut words = vec![
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0x7E04_0280, // v_mov_b32 v2, 0: bin 0 byte offset
            0x7E14_0284, // v_mov_b32 v10, 4: bin 1 byte offset
            0x7E12_02C1, // v_mov_b32 v9, -1: sentinel for lanes that skip the loop
            0xD834_0000,
            0x0000_0201, // ds_write_b32 v1, v2: zero LDS before the barrier
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBF8A_0000, // s_barrier
            0x2C0C_0085, // v_lshrrev_b32 v6, 5, v0: 0 (lanes 0..31) or 1 (lanes 32..63)
            0x340E_0C81, // v_lshlrev_b32 v7, 1, v6
            0x4A0C_0F06, // v_add_nc_u32 v6, v6, v7: 0 or 3
            0x4A0C_0C82, // v_add_nc_u32 v6, 2, v6: 2 rounds (half 0) vs 5 rounds (half 1)
            0xBE8E_047E, // s_mov_b64 s[14:15], exec
            0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: lanes below s0 enter the loop
        ];
        let skip_branch = words.len();
        words.push(0); // patched to s_cbranch_execz after_loop
        words.extend_from_slice(&[
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7E10_0281, // v_mov_b32 v8, 1
        ]);
        let head_word = words.len();
        words.extend_from_slice(&[
            0xD880_0000,
            0x0900_0802, // ds_add_rtn_u32 v9, v2, v8
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        ]);
        if two_blocks {
            words.extend_from_slice(&[
                0xBF82_0001, // s_branch +1 (splits head -> latch)
                0xBF80_0000, // s_nop 0
            ]);
        }
        words.extend_from_slice(&[
            0xD800_0000,
            0x0000_080A, // ds_add_u32 v10, v8
            0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
            0x7DA8_0B06, // v_cmpx_gt_u32 exec, v6, v5
        ]);
        let back_off = -((words.len() + 1 - head_word) as i16) as u16 as u32;
        words.push(0xBF89_0000 | back_off); // s_cbranch_execnz head_word
        let after_loop = words.len();
        words[skip_branch] = 0xBF88_0000 | ((after_loop - (skip_branch + 1)) as u16 as u32);
        words.extend_from_slice(&[
            0xBEFE_040E, // s_mov_b64 exec, s[14:15]
            0xBF8A_0000, // s_barrier
            0xD8D8_0000,
            0x0300_0002, // ds_read_b32 v3, v2
            0xD8D8_0000,
            0x0400_000A, // ds_read_b32 v4, v10
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x3408_0890, // v_lshlrev_b32 v4, 16, v4
            0x3806_0903, // v_or_b32 v3, v3, v4
            0xE070_1000,
            0x8002_0901, // buffer_store_dword v9, v1, s[8:11], 0 offen
            0xE070_1100,
            0x8002_0301, // buffer_store_dword v3, v1, s[8:11], 0 offen offset:256
        ]);
        let mut native = native_of(&words, true, 64);
        if let StageIo::Cs(cs) = &mut native.io {
            cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
        }
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        lower::take_needs();
        let (wave, shader) = lowered_with_wave(&native, &p, &HashSet::new());
        assert_eq!(wave, Some(32), "two_blocks={two_blocks}: looped atomics must stay wave32");
        assert!(lower::take_needs().is_empty());
        let modes = super::bitcode::census::barrier_modes(&shader.dxil).expect("barrier modes");
        assert_eq!(
            modes.iter().filter(|&&m| m == 8).count(),
            2,
            "two_blocks={two_blocks}: both looped atomics must emit fence-only barrier(8), got {modes:?}"
        );
        if let Some(v) = &mut validator {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }

        for s0 in [64u32, 48, 32, 0] {
            let total: u32 = (0..s0).map(|t| if t < 32 { 2 } else { 5 }).sum();
            let packed = total | (total << 16);
            let ran = run_group64_on_hosts(&shader, s0, 128);
            if ran.is_empty() {
                eprintln!("no SM 6.6 hardware device; skipped");
                return;
            }
            for (label, got) in ran {
                for t in 0..64usize {
                    assert_eq!(got[64 + t], packed, "{label}, two_blocks={two_blocks}, s0={s0}, lane={t}");
                    if (t as u32) >= s0 {
                        assert_eq!(got[t], u32::MAX, "{label}, skipped lane {t}");
                    } else {
                        assert!(got[t] < total, "{label}, lane {t} ticket {} >= {total}", got[t]);
                    }
                }
                let mut tickets: Vec<u32> = got[..s0 as usize].to_vec();
                tickets.sort_unstable();
                tickets.dedup();
                assert_eq!(tickets.len(), s0 as usize, "{label}, two_blocks={two_blocks}, s0={s0}: duplicate tickets");
                if s0 == 64 {
                    eprintln!("ran CS_SortRayTiles-style atomic loop (two_blocks={two_blocks}) on {label}");
                }
            }
        }
    }
}

/// Which LDS accesses need the host waves of their console wave to meet
/// ([`lower::LdsOrder`]): before a barrier a lane writes its dword and reads it back (the
/// order counts); after it the lanes read and add with atomics only (it does not: a read
/// there may see another lane's atomic, so it is not taken as alike in every lane).
#[test]
fn lds_accesses_after_the_last_plain_write_need_no_meeting() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xD8D8_0000,
        0x0400_0001, // ds_read_b32 v4, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0xD8D8_0000,
        0x0500_0001, // ds_read_b32 v5, v1
        0xD800_0000,
        0x0000_0001, // ds_add_u32 v1, v0
    ];
    let mut native = native_of(&words, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15;
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let order = lower::lds_order(&p, &st);
    let name = |&(b, i): &(usize, usize)| (p.blocks[b].insts[i].name(), p.blocks[b].insts[i].machine.offset);
    let mut unordered: Vec<_> = order.unordered.iter().map(name).collect();
    unordered.sort_unstable_by_key(|x| x.1);
    let unstable: Vec<_> = order.unstable.iter().map(name).collect();
    assert_eq!(unordered.iter().map(|x| x.0).collect::<Vec<_>>(), ["ds_read_b32", "ds_add_u32"]);
    assert_eq!(unstable.iter().map(|x| x.0).collect::<Vec<_>>(), ["ds_read_b32"]);
    assert!(unordered[0].1 > 0x10, "the read after the barrier");
}

/// A console wave32 program with console lanes (`v_mbcnt`) in a 32 x 2 group: thread (x, y)
/// stores 1 at dword 32y + x. Every dword must be written once: the host's relabelled thread
/// ids are a bijection of the group. A 32-lane host need not give a host wave a 32-aligned run
/// of flat ids (2-D groups are filled from 16 x 2 tiles on NVIDIA and RDNA), so the first flat
/// id of a wave rounded down gave two waves the same ids (issue #1243); the waves now take
/// their threads from a group counter. With `LEOX_THREAD_TICKET=0` (the old rounding) the
/// count of dwords written is printed, not checked: it depends on the card.
#[test]
fn the_console_threads_of_a_two_dimensional_group_are_each_given_once() {
    let words = [
        0xD765_0003, // v_mbcnt_lo_u32_b32 v3, exec_lo, 0
        0x0001_007E,
        0x3408_0285, // v_lshlrev_b32 v4, 5, v1
        0x4A08_0104, // v_add_nc_u32 v4, v4, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 4, // buffer_store_dword v5, v4, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, false, 64);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 5 << 1 | 1 << 11, // 5 user SGPRs, thread ids x and y in v0, v1
        threads: [32, 2, 1],
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let lower_with = |ticket: bool| {
        // SAFETY: tests that read this switch hold ONE_AT_A_TIME
        unsafe { std::env::set_var("LEOX_THREAD_TICKET", if ticket { "1" } else { "0" }) };
        let shader = lowered_on(&native, &p, &HashSet::new(), 32);
        unsafe { std::env::remove_var("LEOX_THREAD_TICKET") };
        shader.expect("lower")
    };
    let shader = lower_with(true);
    let old = lower_with(false);
    assert_ne!(shader.dxil, old.dxil, "the counter is used for a group of two host waves");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let run = |shader: &HostShader| -> Option<Vec<u32>> {
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("the hardware device does not take this program: {e}; not run");
                return None;
            }
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        Some(out[0][..64].to_vec())
    };
    let Some(got) = run(&shader) else { return };
    let missing: Vec<usize> = (0..64).filter(|&i| got[i] != 1).collect();
    assert!(missing.is_empty(), "dwords not written once: {missing:?}");
    if let Some(before) = run(&old) {
        let written = before.iter().filter(|&&d| d == 1).count();
        eprintln!("the old rounding on this device: {written} of 64 dwords written");
    }
    eprintln!("ran on the hardware device: 64 of 64 console threads, each once");
}

// ---- The pair form: a half that left is not waited for, a pair that runs out stores
// ---- nothing more, and programs another form takes do not change (`lower/pair.rs`).

/// `shader` of `threads` threads on the hardware device, with the root constants `constants`
/// (s0, s1, ...) and, with `misses`, a root UAV of the pair-miss entries (root parameter 1,
/// read back after the views). `None` without a device that takes SM 6.6.
fn run_on_card(shader: &HostShader, threads: u32, constants: &[u32], misses: bool) -> Option<Vec<Vec<u32>>> {
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => panic!("the pair form must run on a 32-lane card: {e}"),
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d) = (u.root, u.slot, u.dword)
            && let Some(&v) = constants.get(d as usize)
        {
            ud[u.index as usize] = v;
        }
    }
    let mut roots = vec![(0, Root::Constants(ud))];
    if misses {
        roots.push((1, Root::Uav(vec![0; 2 * super::PAIR_MISS_ENTRIES as usize])));
    }
    let out = host
        .dispatch(&root, &pso, &Dispatch { roots, views: &[View::RawUav(threads)], samplers: &[], groups: [1, 1, 1] })
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out)
}

/// `native` through the whole translation (`emit::emit`) for a host of 32-lane waves, with the
/// pair form switched on or off.
fn ladder(native: &NativeProgram, p: &ir::Program, pair: bool) -> Result<HostShader, ShaderError> {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::Container::parse(&bytes).expect("container");
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let was = lower::pair::TEST_WAVE_PAIR.replace(Some(pair));
    let out = super::emit(&c, native, p, &st, &io, &res);
    lower::pair::TEST_WAVE_PAIR.set(was);
    lower::TEST_HOST_WAVE.set(wave);
    out
}

/// The program lowered in the pair form (`wide`: its wave-wide branches), on a host of 32.
fn in_the_pair_form(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> HostShader {
    lower::with_pair_meetings(|| lowered(native, p, wide)).expect("lower in the pair form")
}

fn branches_of(p: &ir::Program, name: &str) -> HashSet<usize> {
    (0..p.blocks.len()).filter(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name)).collect()
}

/// Thread t's bit `1 << ((t >> 1) & 31)`, OR'd over the console wave by the threads below s0
/// inside `if (t < s0)`, each storing it at dword t.
fn pair_or_words() -> Vec<u32> {
    let mut words = vec![
        0x3410_0082,      // v_lshlrev_b32 v8, 2, v0: thread t's byte address
        0x7E0A_0281,      // v_mov_b32 v5, 1
        0x2C0C_0081,      // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06,      // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000,      // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,      // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0xE070_1000,
        0x8002_0008, // buffer_store_dword v0, v8, s[8:11], 0 offen
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    words
}

/// A lane mask read as data where not every lane runs, and a scalar it sets read after: inside
/// `if (t < s0)` the lanes count those of them with `(t >> 1) < s1` (`s_bcnt1` of a compare's
/// mask) into s7, which every thread stores after the branch (1000 where no lane of the console
/// wave went in).
const LANE_COUNT_WORDS: [u32; 13] = [
    0x3410_0082, // v_lshlrev_b32 v8, 2, v0: thread t's byte address
    0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
    0xBE87_03FF,
    1000,        // s_mov_b32 s7, 1000
    0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
    0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
    0xBF88_0002, // s_cbranch_execz past the count
    0x7D88_0C01, // v_cmp_gt_u32 vcc, s1, v6
    0xBE87_106A, // s_bcnt1_i32_b64 s7, vcc
    0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    0x7E00_0207, // v_mov_b32 v0, s7
    0xE070_1000,
    0x8002_0008, // buffer_store_dword v0, v8, s[8:11], 0 offen
];

/// An OR inside a lane branch in the pair form (the branch taken wave-wide, the halves meeting
/// on their own), every thread of groups of two and three console waves compared with the
/// console wave's OR. The shader notes a run-out in a root UAV.
#[test]
fn halves_meeting_on_their_own_give_each_console_wave_its_or() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for threads in [128u32, 192] {
        let native = native_of(&pair_or_words(), true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let shader = in_the_pair_form(&native, &p, &branches_of(&p, "s_cbranch_execz"));
        assert!(shader.root_uavs.contains(&super::SLOT_PAIR_MISSES));
        for below in [threads, 100, 70, 64, 40, 33, 10, 1] {
            let Some(out) = run_on_card(&shader, threads, &[below], true) else { return };
            let want: Vec<u32> = (0..threads)
                .map(|t| {
                    if t >= below {
                        return 0;
                    }
                    let wave = t & !63;
                    (wave..(wave + 64).min(below)).fold(0, |or, u| or | 1 << ((u >> 1) & 31))
                })
                .collect();
            assert_eq!(out[0][..threads as usize], want[..], "{threads} threads, {below} in the branch");
            assert!(out[1].iter().all(|&d| d == 0), "{threads} threads, {below}: a meeting ran out");
        }
        eprintln!("ran on the hardware device: {threads} threads, every console wave's OR");
    }
}

/// A lane count inside a loop whose trip count differs by lane (`(t & 3) + 1`): at each turn the
/// lanes still in it count those of them with `(t >> 1) > turn` over the console wave and add
/// it. The halves meet inside the loop on their own (the loop's back edge taken wave-wide).
#[test]
fn halves_meet_inside_a_loop_whose_trip_count_differs_by_lane() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let words = [
        0x3410_0082, // v_lshlrev_b32 v8, 2, v0: thread t's byte address
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5: bit (t >> 1) & 31
        0x3616_0083, // v_and_b32 v11, 3, v0: the last turn
        0x7E12_0280, // v_mov_b32 v9, 0: the turn
        0x7E14_0280, // v_mov_b32 v10, 0: the sum
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        // the loop: the lanes still in it with (t >> 1) > turn, counted over the console wave
        0x7D88_1306, // v_cmp_gt_u32 vcc, v6, v9
        0xBE87_106A, // s_bcnt1_i32_b64 s7, vcc
        0x4A14_1407, // v_add_nc_u32 v10, s7, v10
        0x4A12_1281, // v_add_nc_u32 v9, 1, v9
        0x7D88_1709, // v_cmp_gt_u32 vcc, v9, v11: past its last turn
        0x8AFE_6A7E, // s_andn2_b64 exec, exec, vcc
        0xBF89_FFF9, // s_cbranch_execnz to the compare
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xE070_1000,
        0x8002_0A08, // buffer_store_dword v10, v8, s[8:11], 0 offen
    ];
    for threads in [128u32, 192] {
        let native = native_of(&words, true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        // (the loop's own branch, taken wave-wide: it is found by what the lowering names)
        lower::take_needs();
        let _ = lower::with_pair_meetings(|| lowered(&native, &p, &HashSet::new()));
        let needs = lower::take_needs();
        let st = structure::structure(&p).expect("structure");
        let wide: HashSet<usize> =
            lower::with_pair_meetings(|| lower::branches_around(&st, &needs)).unwrap_or_default().into_iter().collect();
        let shader = in_the_pair_form(&native, &p, &wide);
        let Some(out) = run_on_card(&shader, threads, &[], true) else { return };
        let want: Vec<u32> = (0..threads)
            .map(|t| {
                let w = t & !63;
                (0..=(t & 3)).fold(0u32, |sum, turn| {
                    let count = (w..(w + 64).min(threads)).filter(|u| u & 3 >= turn && u >> 1 > turn).count();
                    sum + count as u32
                })
            })
            .collect();
        assert_eq!(out[0][..threads as usize], want[..], "{threads} threads");
        assert!(out[1].iter().all(|&d| d == 0), "{threads} threads: a meeting ran out");
        eprintln!("ran on the hardware device: {threads} threads, every lane's sum");
    }
}

/// [`LANE_COUNT_WORDS`] in the pair form: every console wave's count exact on the card.
#[test]
fn a_lane_count_inside_a_lane_branch_read_after_it_is_exact_in_the_pair_form() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let cases = [(128u32, 20u32), (100, 40), (70, 3), (64, 32), (40, 10), (33, 16), (1, 1)];
    for threads in [128u32, 192] {
        let native = native_of(&LANE_COUNT_WORDS, true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let shader = in_the_pair_form(&native, &p, &branches_of(&p, "s_cbranch_execz"));
        for &(s0, s1) in cases.iter().filter(|c| c.0 <= threads) {
            let Some(out) = run_on_card(&shader, threads, &[s0, s1], true) else { return };
            let want: Vec<u32> = (0..threads)
                .map(|t| {
                    let w = t & !63;
                    let lanes = w..(w + 64).min(threads);
                    if !lanes.clone().any(|u| u < s0) {
                        return 1000;
                    }
                    lanes.filter(|&u| u < s0 && u >> 1 < s1).count() as u32
                })
                .collect();
            assert_eq!(out[0][..threads as usize], want[..], "{threads} threads, s0 {s0}, s1 {s1}");
            assert!(out[1].iter().all(|&d| d == 0), "{threads} threads: a meeting ran out");
        }
        eprintln!("ran on the hardware device: {threads} threads, every console wave's count");
    }
}

/// A half that leaves the program is gone, and its partner stops waiting for it and reads 0 for
/// it, as the console gives for lanes that have left. In every console wave the lanes at or past
/// s2 leave at once (a whole upper half, or more), then [`LANE_COUNT_WORDS`] runs in the pair
/// form: every thread still there stores the count over the lanes still there, the threads that
/// left store nothing, and no meeting runs out (the wait for a half that left would).
#[test]
fn in_the_pair_form_a_half_that_left_is_not_waited_for_and_gives_no_lanes() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut words = vec![
        0x361A_00BF, // v_and_b32 v13, 63, v0: the console lane
        0x7D88_1A02, // v_cmp_gt_u32 vcc, s2, v13
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc: the lanes at or past s2 leave
        0xBF88_000D, // s_cbranch_execz to the end
    ];
    words.extend_from_slice(&LANE_COUNT_WORDS);
    let cases = [(128u32, 20u32, 64u32), (128, 40, 32), (100, 20, 32), (64, 32, 20), (70, 10, 33), (40, 16, 1), (192, 63, 0)];
    for threads in [128u32, 192] {
        let native = native_of(&words, true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        // (the exit's branch and the count's, both taken wave-wide)
        let shader = in_the_pair_form(&native, &p, &branches_of(&p, "s_cbranch_execz"));
        for &(s0, s1, s2) in cases.iter().filter(|c| c.0 <= threads) {
            let Some(out) = run_on_card(&shader, threads, &[s0, s1, s2], true) else { return };
            let want: Vec<u32> = (0..threads)
                .map(|t| {
                    if t & 63 >= s2 {
                        return 0;
                    }
                    let w = t & !63;
                    let there: Vec<u32> = (w..(w + 64).min(threads)).filter(|u| u & 63 < s2).collect();
                    if !there.iter().any(|&u| u < s0) {
                        return 1000;
                    }
                    there.iter().filter(|&&u| u < s0 && u >> 1 < s1).count() as u32
                })
                .collect();
            assert_eq!(out[0][..threads as usize], want[..], "{threads} threads, s0 {s0}, s1 {s1}, s2 {s2}");
            assert!(out[1].iter().all(|&d| d == 0), "{threads} threads, s2 {s2}: a meeting ran out");
        }
        eprintln!("ran on the hardware device: {threads} threads, halves that left not waited for");
    }
}

/// A pair that runs out stores nothing more. The lanes of every upper half spin for `s1` turns
/// (a few milliseconds and more, far past the lower half's polls), and then every lane ORs over
/// its console wave and stores the result. The lower half comes to the meeting at once, waits
/// its polls out with the other half still alive, notes the program in the pair-miss buffer and
/// leaves; the upper half, at the meeting after its spin, finds it marked, or has left in the
/// loop limit. No thread stores, and the note names the program.
#[test]
fn a_pair_that_runs_out_stores_nothing_more_and_notes_its_program() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut words = vec![
        0x3410_0082, // v_lshlrev_b32 v8, 2, v0: thread t's byte address
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5: bit (t >> 1) & 31
        0x2C16_0085, // v_lshrrev_b32 v11, 5, v0
        0x3616_1681, // v_and_b32 v11, 1, v11: 1 in an upper half
        0x1616_1601, // v_mul_u32_u24 v11, s1, v11: the turns it spins
        0x7E12_0280, // v_mov_b32 v9, 0: the turn
        0x7E14_0280, // v_mov_b32 v10, 0
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
    ];
    // the spin: x = x * x + turn, four times a turn (no closed form for the card's compiler to
    // find), the turn counted up to v11 (per lane, no meeting inside)
    let adds = 64;
    for _ in 0..adds / 2 {
        words.push(0x1614_150A); // v_mul_u32_u24 v10, v10, v10
        words.push(0x4A14_130A); // v_add_nc_u32 v10, v10, v9
    }
    words.extend_from_slice(&[
        0x4A12_1281, // v_add_nc_u32 v9, 1, v9
        0x7D88_1709, // v_cmp_gt_u32 vcc, v9, v11: past its last turn
        0x8AFE_6A7E, // s_andn2_b64 exec, exec, vcc
        0xBF89_0000 | (0x1_0000 - (adds + 4)), // s_cbranch_execnz to the first add
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x4A00_1407, // v_add_nc_u32 v0, s7, v10: the spin's result is used
        0xE070_1000,
        0x8002_0008, // buffer_store_dword v0, v8, s[8:11], 0 offen
    ]);
    let key = 0x0000_0107u32;
    for threads in [128u32, 192] {
        let native = native_of(&words, true, threads);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let was = lower::pair::PROGRAM_KEY.replace(key);
        let shader = in_the_pair_form(&native, &p, &HashSet::new());
        lower::pair::PROGRAM_KEY.set(was);
        assert!(shader.root_uavs.contains(&super::SLOT_PAIR_MISSES));
        // (the loop's trip count is under the translator's limit: a spin of 2^19 turns)
        let Some(out) = run_on_card(&shader, threads, &[0, 1 << 19], true) else { return };
        assert!(
            out[0][..threads as usize].iter().all(|&d| d == 0),
            "{threads} threads: a pair that ran out stored {:x?}",
            &out[0][..threads as usize]
        );
        let at = 2 * (key % super::PAIR_MISS_ENTRIES) as usize;
        assert_eq!(out[1][at], key, "{threads} threads: the note names the program");
        assert!(out[1][at + 1] >= 1, "{threads} threads: the run-out is counted");
        eprintln!("ran on the hardware device: {threads} threads, {} run-outs noted, nothing stored", out[1][at + 1]);
    }
}

/// What translated before the pair form translates as it did: a program another form takes comes
/// out byte for byte the same with the form on and off, and a program whose halves part ways
/// (the lanes at or past s2 leave at once, the others loop a number of times that differs between
/// the halves, counting with `s_bcnt1` of a compare's mask) too. Groups of two and three console
/// waves.
#[test]
fn the_pair_form_leaves_every_program_another_form_takes_as_it_was() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let parts_ways = [
        0x3410_0082, // v_lshlrev_b32 v8, 2, v0: thread t's byte address
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x7E14_0280, // v_mov_b32 v10, 0: the sum
        0x7D88_0002, // v_cmp_gt_u32 vcc, s2, v0
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc: the threads at or past s2 leave
        0xBF88_0010, // s_cbranch_execz to the end
        0x2C16_0085, // v_lshrrev_b32 v11, 5, v0
        0x3616_1681, // v_and_b32 v11, 1, v11: the half
        0x3618_0081, // v_and_b32 v12, 1, v0
        0x4A16_170C, // v_add_nc_u32 v11, v12, v11: the last turn
        0x7E12_0280, // v_mov_b32 v9, 0: the turn
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0x7D88_1306, // v_cmp_gt_u32 vcc, v6, v9
        0xBE87_106A, // s_bcnt1_i32_b64 s7, vcc
        0x4A14_1407, // v_add_nc_u32 v10, s7, v10
        0x4A12_1281, // v_add_nc_u32 v9, 1, v9
        0x7D88_1709, // v_cmp_gt_u32 vcc, v9, v11: past its last turn
        0x8AFE_6A7E, // s_andn2_b64 exec, exec, vcc
        0xBF89_FFF9, // s_cbranch_execnz to the compare
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xE070_1000,
        0x8002_0A08, // buffer_store_dword v10, v8, s[8:11], 0 offen
    ];
    let programs: [(&str, Vec<u32>); 3] = [
        ("an OR in a lane branch", pair_or_words()),
        ("a lane count in a lane branch", LANE_COUNT_WORDS.to_vec()),
        ("halves that part ways", parts_ways.to_vec()),
    ];
    for threads in [128u32, 192] {
        for (name, words) in &programs {
            let native = native_of(words, true, threads);
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            match (ladder(&native, &p, true), ladder(&native, &p, false)) {
                (Ok(on), Ok(off)) => {
                    assert!(on.dxil == off.dxil, "{name}, {threads} threads: the pair form changed its translation");
                    assert!(!on.root_uavs.contains(&super::SLOT_PAIR_MISSES), "{name}, {threads} threads");
                }
                (Err(on), Err(off)) => assert_eq!(on.to_string(), off.to_string(), "{name}, {threads} threads"),
                (on, off) => {
                    // only a program no other form takes may come out with the form: its note buffer
                    let on = on.expect("the form only adds translations");
                    assert!(off.is_err(), "{name}, {threads} threads");
                    assert!(on.root_uavs.contains(&super::SLOT_PAIR_MISSES), "{name}, {threads} threads");
                    eprintln!("{name}, {threads} threads: no other form takes it; the pair form does");
                }
            }
        }
    }
}

/// In a dispatch counted in threads, whose threads past the count leave before the counts of
/// lanes that left are made, a half that ran out carries on as before: the lowering has no
/// run-out note and takes no part in the counts.
#[test]
fn a_counted_dispatch_keeps_the_meetings_as_they_were() {
    let native = native_of(&pair_or_words(), true, 128);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let wide = branches_of(&p, "s_cbranch_execz");
    let counted =
        lower::with_pair_meetings(|| lowered_counted(&native, &p, &wide, 32, true)).expect("lower, counted");
    assert!(!counted.root_uavs.contains(&super::SLOT_PAIR_MISSES));
    let plain = in_the_pair_form(&native, &p, &wide);
    assert!(plain.root_uavs.contains(&super::SLOT_PAIR_MISSES));
}

/// Builds a 64-thread console wave64 compute program with no lane reads and no LDS where
/// `writer` loads, increments, and stores `uav[2 * group_id]`, and `reader` subsequently loads
/// `uav[2 * group_id]` and stores the observed value to `uav[2 * group_id + 1]`.
/// When `branched` is true, each role sits inside an `s_cbranch_execz` per-lane branch separated
/// by a convergent join block; when false, both roles execute masked in one convergent block.
fn cross_half_uav_order_program(writer: u32, reader: u32, branched: bool) -> NativeProgram {
    assert!(writer < 64 && reader < 64);
    let mut words = vec![
        0x7E06_0205, // v_mov_b32 v3, s5 (GroupId.x)
        0x3406_0683, // v_lshlrev_b32 v3, 3, v3 (byte offset = group_id * 8)
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
        0x7D84_0000 | (0x80 + writer), // v_cmp_eq_u32 vcc, writer, v0
        0xBE8C_246A,                   // s_and_saveexec_b64 s[12:13], vcc
    ];
    if branched {
        words.push(0xBF88_0005); // s_cbranch_execz over load + add + store (5 words)
    }
    words.extend_from_slice(&[
        0xE030_1000,
        0x8002_0103, // buffer_load_dword v1, v3, s[8:11], 0 offen
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1
        0xE070_1000,
        0x8002_0103, // buffer_store_dword v1, v3, s[8:11], 0 offen
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7D84_0000 | (0x80 + reader), // v_cmp_eq_u32 vcc, reader, v0
        0xBE8C_246A,                   // s_and_saveexec_b64 s[12:13], vcc
    ]);
    if branched {
        words.push(0xBF88_0004); // s_cbranch_execz over load + store (4 words)
    }
    words.extend_from_slice(&[
        0xE030_1000,
        0x8002_0203, // buffer_load_dword v2, v3, s[8:11], 0 offen
        0xE070_1004,
        0x8002_0203, // buffer_store_dword v2, v3, s[8:11], 0 offen offset:4
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        S_ENDPGM,
    ]);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (5 << 1) | (1 << 7), // 5 user SGPRs (s0..s4) + GroupId.x in s5
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn lower_uav_order_case(
    native: &NativeProgram,
    host_wave: u32,
    uav_order_enabled: Option<bool>,
) -> (Option<u32>, HostShader) {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let prev_wave = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let prev_ord = lower::TEST_UAV_ORDER.replace(uav_order_enabled);
    let lowered = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_UAV_ORDER.set(prev_ord);
    lower::TEST_HOST_WAVE.set(prev_wave);
    let lowered = lowered.expect("lower");
    let wave_size = lowered.wave_size;
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    (wave_size, shader)
}

/// Regression test for upstream #3766: a wave64 compute shader with no lane reads and no
/// LDS where one half writes a UAV dword and the other half subsequently loads it without an
/// `s_barrier`.
/// - On 64-lane hosts (`host_wave = 64`): requests `WaveSize(64)` at zero barrier cost.
/// - On 32-lane hosts (`host_wave = 32`): emits `dx.op.barrier(1 | 2)` (sync + UAV fence),
///   validates cleanly with `dxil.dll`, and runs 256 dispatches on hardware with 0 stale reads,
///   while the negative control without the barrier exhibits stale reads on hardware.
#[test]
fn wave64_uav_write_then_read_without_lane_reads_or_lds_orders_across_halves() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).ok();

    for &(writer, reader, branched, label) in &[
        (5u32, 40u32, true, "5->40 branched"),
        (40u32, 5u32, true, "40->5 branched"),
        (5u32, 40u32, false, "5->40 masked"),
        (40u32, 5u32, false, "40->5 masked"),
    ] {
        let native = cross_half_uav_order_program(writer, reader, branched);

        // (a) 64-lane host: emits WaveSize(64) and zero barriers.
        let (wave64_meta, shader64) = lower_uav_order_case(&native, 64, None);
        assert_eq!(wave64_meta, Some(64), "{label}: 64-lane host must request WaveSize(64)");
        let modes64 = super::bitcode::census::barrier_modes(&shader64.dxil).expect("barrier modes");
        assert!(
            modes64.is_empty(),
            "{label}: 64-lane host should emit zero barriers, got {modes64:?}"
        );
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut shader64.dxil.clone())
                .unwrap_or_else(|e| panic!("{label} (64-lane) DXIL invalid: {e}"));
        }

        // (b) 32-lane host: emits dx.op.barrier(1 | 2) = 3, validates with dxil.dll, and runs
        // 256 dispatches on hardware with 0 stale reads.
        let (wave32_meta, shader32) = lower_uav_order_case(&native, 32, None);
        assert_eq!(wave32_meta, None, "{label}: 32-lane host should not force WaveSize(64)");
        let modes32 = super::bitcode::census::barrier_modes(&shader32.dxil).expect("barrier modes");
        assert_eq!(
            modes32,
            vec![1 | 2],
            "{label}: 32-lane host must emit one group+UAV barrier (mode 3), got {modes32:?}"
        );
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut shader32.dxil.clone())
                .unwrap_or_else(|e| panic!("{label} (32-lane) DXIL invalid: {e}"));
        }

        if let Some(host) = &host {
            let (root, pso) = host
                .compute_pipeline(&shader32)
                .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
            let groups = 16u32;
            let ud = vec![0u32; shader32.user_data_dwords().max(1) as usize];
            let mut stale = 0u32;
            for _ in 0..256 {
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud.clone()))],
                            views: &[View::RawUav(2 * groups)],
                            samplers: &[],
                            groups: [groups, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
                let data = &out[0];
                for g in 0..groups as usize {
                    if data[2 * g] != 1 || data[2 * g + 1] != 1 {
                        stale += 1;
                    }
                }
            }
            assert_eq!(
                stale, 0,
                "{label}: expected 0 stale reads across 256 dispatches ({} waves), got {stale}",
                256 * groups
            );
            eprintln!("{label}: 0 / 256 dispatches stale ({} waves on hardware)", 256 * groups);
        }
    }

    // Negative control on hardware: without the UAV ordering barrier, the branched cross-half
    // write->read races on a 32-lane GPU and produces stale reads.
    if let Some(host) = &host {
        let mut unfixed_stale = 0u32;
        for &(writer, reader) in &[(5u32, 40u32), (40u32, 5u32)] {
            let native = cross_half_uav_order_program(writer, reader, true);
            let (_, unfixed) = lower_uav_order_case(&native, 32, Some(false));
            let modes = super::bitcode::census::barrier_modes(&unfixed.dxil).expect("barrier modes");
            assert!(modes.is_empty(), "negative control must emit 0 barriers, got {modes:?}");
            let (root, pso) = host.compute_pipeline(&unfixed).expect("negative control pipeline");
            let groups = 64u32;
            let ud = vec![0u32; unfixed.user_data_dwords().max(1) as usize];
            for _ in 0..64 {
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud.clone()))],
                            views: &[View::RawUav(2 * groups)],
                            samplers: &[],
                            groups: [groups, 1, 1],
                        },
                    )
                    .expect("negative control dispatch");
                for g in 0..groups as usize {
                    if out[0][2 * g + 1] != 1 {
                        unfixed_stale += 1;
                    }
                }
            }
        }
        eprintln!("negative control without barrier: {unfixed_stale} stale reads observed on hardware");
        assert!(
            unfixed_stale > 0,
            "negative control without barrier must reproduce cross-half stale reads on a 32-lane GPU"
        );
    }
}

/// Negative controls for cross-half UAV ordering:
/// - Write-only, read-only, and straight-line read-then-write wave64 compute shaders emit ZERO
///   extra `dx.op.barrier` calls on 32-lane hosts and do not force `WaveSize(64)` on 64-lane hosts.
/// - Wave32 compute shaders with UAV write->read emit ZERO extra `dx.op.barrier` calls.
/// - A UAV write->read inside a single divergent per-lane branch emits a fence-only barrier
///   (`mode == 2`, never a group sync) and executes on hardware without deadlocking when one half
///   skips the branch.
#[test]
fn wave64_uav_order_negative_controls_and_divergent_safety() {
    // 1. Write-only wave64 compute shader: zero barriers, no WaveSize(64).
    let write_only = native_of(
        &[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xE070_1000,
            0x8002_0001, // buffer_store_dword v0, v1, s[8:11], 0 offen
        ],
        true,
        64,
    );
    let (w64, s64) = lower_uav_order_case(&write_only, 64, None);
    let (_, s32) = lower_uav_order_case(&write_only, 32, None);
    assert_eq!(w64, None, "write-only wave64 must not force WaveSize(64)");
    assert!(super::bitcode::census::barrier_modes(&s64.dxil).unwrap().is_empty());
    assert!(
        super::bitcode::census::barrier_modes(&s32.dxil).unwrap().is_empty(),
        "write-only wave64 must emit 0 barriers"
    );

    // 2. Read-only wave64 compute shader (loads from UAV): zero barriers, no WaveSize(64).
    let read_only = native_of(
        &[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xE030_1000,
            0x8002_0201, // buffer_load_dword v2, v1, s[8:11], 0 offen
        ],
        true,
        64,
    );
    let (w64, _) = lower_uav_order_case(&read_only, 64, None);
    let (_, s32) = lower_uav_order_case(&read_only, 32, None);
    assert_eq!(w64, None, "read-only wave64 must not force WaveSize(64)");
    assert!(
        super::bitcode::census::barrier_modes(&s32.dxil).unwrap().is_empty(),
        "read-only wave64 must emit 0 barriers"
    );

    // 3. Straight-line read-modify-write (load before store, no load after store): zero barriers.
    let rmw_only = native_of(
        &[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xE030_1000,
            0x8002_0201, // buffer_load_dword v2, v1, s[8:11], 0 offen
            0x4A04_0481, // v_add_nc_u32 v2, 1, v2
            0xE070_1000,
            0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        ],
        true,
        64,
    );
    let (w64, _) = lower_uav_order_case(&rmw_only, 64, None);
    let (_, s32) = lower_uav_order_case(&rmw_only, 32, None);
    assert_eq!(w64, None, "straight-line RMW wave64 must not force WaveSize(64)");
    assert!(
        super::bitcode::census::barrier_modes(&s32.dxil).unwrap().is_empty(),
        "straight-line RMW wave64 must emit 0 barriers"
    );

    // 4. Wave32 compute shader with UAV store -> load: zero barriers.
    let wave32_store_load = native_of(
        &[
            0xE070_0000,
            0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
            0xE030_0000,
            0x8002_0100, // buffer_load_dword v1, off, s[8:11], 0
            0xE070_0004,
            0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0 offset:4
        ],
        false,
        64,
    );
    let (_, s32) = lower_uav_order_case(&wave32_store_load, 32, None);
    assert!(
        super::bitcode::census::barrier_modes(&s32.dxil).unwrap().is_empty(),
        "wave32 program must emit 0 UAV ordering barriers"
    );

    // 5. Divergent same-region UAV write -> read (inside `if (v0 < s0)`): must NEVER emit a
    // group sync (bit 0) inside the divergent block, and must execute on hardware without hanging
    // when half 1 skips the branch (`s0 = 16`).
    let divergent_write_read = native_of(
        &[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0 (v0 < s0)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0006, // s_cbranch_execz over store + load + store (6 words)
            0xE070_1000,
            0x8002_0001, // buffer_store_dword v0, v1, s[8:11], 0 offen
            0xE030_1000,
            0x8002_0201, // buffer_load_dword v2, v1, s[8:11], 0 offen
            0xE070_1000,
            0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        ],
        true,
        64,
    );
    let (_, div32) = lower_uav_order_case(&divergent_write_read, 32, None);
    let div_modes = super::bitcode::census::barrier_modes(&div32.dxil).expect("barrier modes");
    assert_eq!(
        div_modes,
        vec![2],
        "divergent UAV write->read must emit fence-only barrier(2), never group sync, got {div_modes:?}"
    );
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut div32.dxil.clone()).expect("divergent DXIL invalid");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if let Ok(host) = Host::new(false) {
        let (root, pso) = host.compute_pipeline(&div32).expect("divergent pipeline");
        let mut ud = vec![0u32; div32.user_data_dwords().max(1) as usize];
        ud[0] = 16; // only lanes 0..15 enter; upper half (32..63) skips completely
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect("divergent dispatch must not deadlock");
        let expected: Vec<u32> = (0..64).map(|i| if i < 16 { i } else { 0 }).collect();
        assert_eq!(out[0], expected);
    }
}
