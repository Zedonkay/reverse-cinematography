# Infrastructure audit

Two independent reviewers audited the implementation after the first complete CPU run. The science reviewer derived expected outcomes from the protocol before reading code. The implementation reviewer traced normal entry points and constructed failure cases. Both reran the affected audits after fixes.

| Outcome | Scope | Evidence |
|---|---|---|
| **PASS** | CPU end-to-end workflow | Thirteen protocol tests passed. The CLI rendered 15 fixture portraits from five identities, trained all three heads for two epochs with seed 0, and scored validation and held-out test pairs. Three of six test portraits were included. The other three, all from one identity, were excluded across the conditions. Direction, resolvable extent, and multi-source metrics all received fixture coverage. |
| **PASS** | RTX 4090 synthetic workflow | The desktop run at `02ce58e` used PyTorch `2.7.1+cu128` with CUDA 12.8. All three heads trained for two epochs, and validation and held-out test evaluation completed on CUDA. The run used generated fixtures and the analytic baseline. The desktop report recorded 38,480,896 bytes of peak CUDA allocation. Evidence was reported from `work/gpu-smoke/summary.json` and `work/gpu-smoke/run.log`. |
| **PASS** | Optics and radiometry | Independent left/right/high and mirror-ball sign checks passed. The optics entry point recovered synthetic lights within 3.59°, 1.08°, and 2.19° respectively. The calibrated color test exercised an off-diagonal matrix, colored contributions, dark subtraction, post-composite exposure and tone, and conservation of integrated RGB ground truth. Generated 16-bit PNG levels and a native POLAR parquet rotation survived ingestion. |
| **PASS** | Pairing, selection and source scoring | The three heads share seven input channels, initial parameters, optimization, and batch order. Training completed after test maps were made unavailable. Test scoring refused a changed metric rule after the protocol was locked. One-to-one matching found both pairs in a greedy-trap fixture. The 70% plus 23% recovery case produced 0.93 weighted recall, with a false positive represented in precision. |
| **PASS** | Restart and disk | An undersized budget refused staged extraction. A restart removed a private interrupted partial, kept completed products, and extracted only selected archive members. A simulated epoch-two write interruption left epoch one readable and resumed to the same validation history and best tensors as uninterrupted CPU training. Identical CLI replays retained byte-identical checkpoints and reports. |
| **PASS** | Fallback fixtures | Generated FaceOLAT and BecomingLit tables exercised indexing and duration normalization. A synthetic registered panorama and room-held-out transfer exercised validation-only fixed fusion. A separate room-adapted CPU run trained without its two test-room maps and later scored both rooms and reported identity overlap. A missed-face stub recorded the exclusion independently of the successful geometric fit. The supplied-frame gallery check retained all twelve titles and displayed a failed-fit reason. |
| **FAIL, fixed and retested** | Initial scientific regressions | The audits reproduced split leakage through scaled and renamed arrangements, stale rendered maps, incorrectly ordered color calibration, mutable native crop origins, unsupported width scores for fragmented truth, tied-peak overcounting, and quantized limbus or high-depth image decoding errors. Focused reruns passed after correction. |
| **FAIL, fixed and retested** | Initial execution regressions | The implementation used CUDA bilinear resize backward with strict deterministic training. The documented conflict was removed by using nearest-neighbor resize in all three heads. A temporary-name incompatibility with PyTorch checkpoint writes was also reproduced and fixed. The repaired checkpoint path and replay passed on CPU. The corrected heads also passed the synthetic RTX 4090 run. |
| **UNVERIFIED** | Calibrated real data | The full POLAR/FaceOLAT releases, BecomingLit captures, and SPLiT measured pairs were unavailable. USC direct and mirror archive transfers failed at DNS resolution in the execution workspace. USC ingestion starts with native linear frames exported from the vendor's DCT archive. Actual calibration, native eye usability, extraction peak usage, and throughput remain unmeasured. |
| **UNVERIFIED** | Released networks | Released SPLiT and SAM 3/SAM 2.1 checkpoint inference awaits the model weights and inputs. The public SPLiT checkpoint download failed at DNS resolution in the original audit workspace. The released model wrappers were inspected against the official source. |
| **UNVERIFIED** | Film case studies | No user-supplied frames were present. Generated examples exercised the gallery structure and failure presentation. The final interpretations and successful-fit real-frame path require those inputs. |

The fixture smoke uses an analytic face baseline in place of the released checkpoint. Its metric differences are plumbing evidence. It cannot answer whether corneal imaging improves lighting estimation on people.

## Reproduction

```bash
python -m pip install -e '.[ingest,report,test]'
python -m pytest -q
python -m reverse_cinematography smoke work/smoke
python -m reverse_cinematography smoke work/smoke
python -m reverse_cinematography optics-pilot work/smoke work/smoke/fixture-inputs/fit.json
python -m reverse_cinematography plot work/smoke/training/test-report.json work/smoke/plots
```

For a CUDA reproduction, use a CUDA-enabled PyTorch environment and run the fixture, then train and evaluate in a dedicated CUDA run directory.

```bash
root=work/gpu-fixture
python -m reverse_cinematography smoke "$root"
python -m reverse_cinematography train "$root" "$root/fixture-inputs/study.json" \
  "$root/training-cuda" --seeds 0 --epochs 2 --batch-size 2 --device cuda
for split in val test; do
  python -m reverse_cinematography evaluate "$root" "$root/fixture-inputs/study.json" \
    "$root/training-cuda" "$root/fixture-inputs/metrics.json" --split "$split" --device cuda
done
```

Development settings that still need real data include the fixed camera registration, fit thresholds, source thresholds and matching tolerance for the selected rig. The disk fixture verifies guard behavior with a small archive. It does not estimate the native FaceOLAT extraction peak.
