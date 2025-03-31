import subprocess
import os

fig = "5c"

if __name__ == "__main__":    
    if fig == "1":
        subprocess.run(["python", "-m", "experiments.LV_utils.gen_sparseLV_dset"])
        subprocess.run(["python", "-m", "experiments.fig1.infer_sparseLV_short"])
        subprocess.run(["python", "-m", "experiments.fig1.plot_fig1"])
    elif fig == "2a":
        subprocess.run(["python", "-m", "experiments.LV_utils.gen_sparseLV_dset"])
        if not os.path.exists('results/sim/exp02_LVSparse_wt/out_refined_attn_vd.pt'):
            subprocess.run(["python", "-m", "experiments.LV_utils.train_attn_network_LVSparse"])
        subprocess.run(["python", "-m", "experiments.fig2a.infer_sparseLV_ablation"])
        subprocess.run(["python", "-m", "experiments.fig2a.plot_fig2a"])
    elif fig == "2b":
        subprocess.run(["python", "-m", "experiments.SAWB_utils.gen_SAWB_dset"])
        if not os.path.exists('results/sim/exp05_SAWB/out_refined_attn_64.pt'):
            if not os.path.exists('results/sim/exp05_SAWB/out_amortized_testattn_train.pt'):
                subprocess.run(["python", "-m", "experiments.SAWB_utils.train_attn_network_SAWB"])
            subprocess.run(["python", "-m", "experiments.SAWB_utils.refine_attn_network_SAWB"])
        subprocess.run(["python", "-m", "experiments.fig2b.infer_SAWB_ablation"])
        subprocess.run(["python", "-m", "experiments.fig2b.plot_fig2b"])
    elif fig == "5a":
        subprocess.run(["python", "-m", "experiments.LV_utils.gen_denseLV_dset"])
        subprocess.run(["python", "-m", "experiments.fig5a.train_archer"])
        subprocess.run(["python", "-m", "experiments.fig5a.train_archer_trans"])
        subprocess.run(["python", "-m", "experiments.fig5a.infer_denseLV"])
        subprocess.run(["python", "-m", "experiments.fig5a.plot_fig5a"])
    elif fig == "5b":
        subprocess.run(["python", "-m", "experiments.LV_utils.gen_sparseLV_dset"])
        subprocess.run(["python", "-m", "experiments.fig5b.train_archer"])
        subprocess.run(["python", "-m", "experiments.fig5b.train_archer_trans"])
        if not os.path.exists('results/sim/exp02_LVSparse_wt/out_refined_attn_vd.pt'):
            subprocess.run(["python", "-m", "experiments.LV_utils.train_attn_network_LVSparse"])
        subprocess.run(["python", "-m", "experiments.fig5b.infer_sparseLV"])
        subprocess.run(["python", "-m", "experiments.fig5b.plot_fig5b"])
    elif fig == "5c":
        subprocess.run(["python", "-m", "experiments.SAWB_utils.gen_SAWB_dset"])
        subprocess.run(["python", "-m", "experiments.fig5c.train_archer"])
        subprocess.run(["python", "-m", "experiments.fig5c.train_archer_trans"])
        if not os.path.exists('results/sim/exp05_SAWB/out_refined_attn_64.pt'):
            if not os.path.exists('results/sim/exp05_SAWB/out_amortized_testattn_train.pt'):
                subprocess.run(["python", "-m", "experiments.SAWB_utils.train_attn_network_SAWB"])
            subprocess.run(["python", "-m", "experiments.SAWB_utils.refine_attn_network_SAWB"])
        subprocess.run(["python", "-m", "experiments.fig5c.infer_SAWB"])
        subprocess.run(["python", "-m", "experiments.fig5c.plot_fig5c"])
        subprocess.run(["python", "-m", "experiments.fig5c.plot_fig9"])
    elif fig == "6":
        subprocess.run(["python", "-m", "experiments.fig6.genLVdset"])
        subprocess.run(["python", "-m", "experiments.fig6.train_attn_network"])
        subprocess.run(["python", "-m", "experiments.fig6.infer_theta"])
        subprocess.run(["python", "-m", "experiments.fig6.plot_fig6"])
    elif fig == "7":
        subprocess.run(["python", "-m", "experiments.LV_utils.gen_sparseLV_dset"])
        if not os.path.exists('results/sim/exp02_LVSparse_wt/out_refined_attn_vd.pt'):
            subprocess.run(["python", "-m", "experiments.LV_utils.train_attn_network_LVSparse"])
        if not os.path.exists('results/sim/exp02_LVSparse_wt/out_natgrad_normalized.pt'):
            subprocess.run(["python", "-m", "experiments.fig5b.infer_sparseLV"])

        subprocess.run(["python", "-m", "experiments.fig7.train_semiam_network"])
        subprocess.run(["python", "-m", "experiments.fig7.infer_semiam"])
        subprocess.run(["python", "-m", "experiments.fig7.plot_fig7"])
    elif fig == "8":
        subprocess.run(["python", "-m", "experiments.fig8.genSCONdset"])
        subprocess.run(["python", "-m", "experiments.fig8.infer_SCON"])
        subprocess.run(["python", "-m", "experiments.fig8.infer_SCON_short"])
        subprocess.run(["python", "-m", "experiments.fig8.plot_fig8"])
