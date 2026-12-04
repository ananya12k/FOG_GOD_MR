#!/bin/bash
# Rebuild every number/figure of docs/REPORT.pdf from the SubT-only FogFeat model (fs_vhs_s0).
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark; P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
$P report_fig_smoke.py > logs/rep_smoke.log 2>&1
$P report_fig_matches.py > logs/rep_match.log 2>&1
$P diag_caches.py ../docs/report/fs_diag_dense.csv "tri_matches.npz,tri_matches_aliked.npz,tri_matches_aliked_fs_vhs_s0.npz" $(grep LVS logs/fg_seqs.txt | grep dense) > logs/rep_diag.log 2>&1
$P ingap_json.py fs_vhs_s0Y_gs fs_vhs_s0Y_gsb mmRY_gs > logs/rep_ingap.log 2>&1
$P report_data.py > logs/rep_data.log 2>&1
$P plot_improved.py > logs/rep_traj.log 2>&1
$P report_fig_failure.py > /dev/null 2>&1
$P render_maps.py ../docs/report/f_maps.png fs_vhs_s0Y_gs SmokeRoom_s2 LVS_TempleShort_mid LVS_ForestMedium_light > logs/rep_maps.log 2>&1
cd ../docs && $P make_report.py
