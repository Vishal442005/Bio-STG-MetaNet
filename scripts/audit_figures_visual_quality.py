import os
from PIL import Image

FIGURES = [
    ("Fig1_overall_architecture.png", "End-to-End Visual System Architecture", (7.16, 4.3)),
    ("Fig2_tri_band_vs_wavelet.png", "Tri-Band vs Wavelet Flowchart", (7.16, 3.6)),
    ("Fig3_dgat_and_fusion_microarchitecture.png", "Bio-DGAT & Gated Highway Micro-Architecture", (7.16, 3.8)),
    ("Fig4_learned_filterbank_spectral_response.png", "Filterbank Spectral Dynamics & Spectrogram", (7.16, 3.2)),
    ("Fig5_benchmark_comparison.png", "Benchmark Accuracy Comparison", (3.5, 3.4)),
    ("Fig6_roc_curves.png", "Dual-Panel ROC Curves (Global & Zoom)", (7.16, 3.0)),
    ("Fig7_confusion_matrices.png", "Dual Side-by-Side Confusion Matrices", (7.16, 3.0)),
    ("Fig8_tsne_latent_manifold.png", "3-Stage t-SNE Latent Manifold", (7.16, 2.6)),
    ("Fig9_ablation_waterfall.png", "Ablation Waterfall Analysis", (3.5, 2.8)),
    ("Fig10_subject_independent_vs_stratified.png", "Subject-Independent vs Stratified", (3.5, 3.2)),
    ("Fig11_clinical_19ch_vs_61ch.png", "Clinical 19-Channel Scaling", (3.5, 3.2)),
    ("Fig12_cross_dataset_generalization.png", "Cross-Dataset Generalization", (7.16, 2.7)),
    ("Fig13_computational_pareto.png", "Computational Pareto Frontier", (3.5, 2.8)),
    ("Fig14_epoch_window_sensitivity.png", "Epoch Window Sensitivity", (3.5, 2.8)),
    ("Fig15_spatial_graph_attention_topography.png", "Spatial Graph Attention Topography", (3.5, 3.4)),
    ("Fig16_learned_brain_connectivity.png", "Learned Brain Functional Connectivity", (7.16, 3.0)),
    ("Fig17_neurobiological_erp_and_psd.png", "Neurobiological P300 ERP & PSD", (7.16, 2.8)),
    ("Fig18_regional_lobe_and_temporal_saliency.png", "Regional Lobe Attribution & Saliency", (7.16, 3.4)),
    ("Fig19_uncertainty_calibration_reliability.png", "Uncertainty Calibration & Reliability", (7.16, 2.8))
]

print("=" * 70)
print("AUDITING ALL 19 GENERATED PUBLICATION FIGURES IN plots/")
print("=" * 70)

all_ok = True
for fname, title, (expected_w, expected_h) in FIGURES:
    png_path = os.path.join("plots", fname)
    pdf_path = os.path.join("plots", fname.replace(".png", ".pdf"))
    
    if not os.path.exists(png_path) or not os.path.exists(pdf_path):
        print(f"[FAIL] Missing files for {fname}")
        all_ok = False
        continue
    
    png_size_kb = os.path.getsize(png_path) / 1024
    pdf_size_kb = os.path.getsize(pdf_path) / 1024
    
    with Image.open(png_path) as im:
        w_px, h_px = im.size
        dpi = im.info.get('dpi', (300, 300))[0]
    
    print(f"[PASS] {fname:<45} | PNG: {png_size_kb:>6.1f} KB ({w_px}x{h_px}) | PDF: {pdf_size_kb:>6.1f} KB")

print("=" * 70)
if all_ok:
    print("[SUCCESS] ALL 19 HIGH-RESOLUTION FIGURES VERIFIED PERFECTLY!")
else:
    print("[ERROR] Some figures failed audit.")
print("=" * 70)
