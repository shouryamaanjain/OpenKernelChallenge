cd /work/muse_moe_w4a16
bash scratch/v263_check.sh
echo "== xlab76 dry (native)"; flock /work/.gpu.lock timeout 1200 python3 scratch/run_prepare.py sub_xlab76.py 2>&1 | grep -v "^xlab step\|^    " | tail -40
