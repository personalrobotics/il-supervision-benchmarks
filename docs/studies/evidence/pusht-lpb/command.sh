set -u
cd ~/code/ilsb-92
echo "start $(date -u +%FT%TZ) host $(hostname) load $(cut -d' ' -f1-3 /proc/loadavg) commit $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
/home/siddh/code/ilsb-dp-envs/lerobot-e36045c/bin/python -c "import torch, lerobot, importlib.metadata as m; print('torch', torch.__version__, 'lerobot', m.version('lerobot'), 'gym-pusht', m.version('gym-pusht'), torch.cuda.get_device_name())"
for c in fit calibrate smoke; do
  echo "== $c $(date -u +%FT%TZ)"
  /home/siddh/code/ilsb-dp-envs/lerobot-e36045c/bin/python tools/pusht_lpb/lpb.py $c --train /home/siddh/code/ilsb-dp-ref-e36045c/runs/20261116T025932Z-pusht-diffusion-reference/data/01e174911395cfc719c88fccddd999ceb477a84c2e8fe175247bb36813195c95/train --held-out /home/siddh/code/ilsb-dp-ref-e36045c/runs/20261116T025932Z-pusht-diffusion-reference/data/01e174911395cfc719c88fccddd999ceb477a84c2e8fe175247bb36813195c95/held_out --checkpoint /home/siddh/code/ilsb-dp-ref-e36045c/runs/20261116T025932Z-pusht-diffusion-reference/work/14553001919e84a4a1d8e527/work/train/checkpoints/100000/pretrained_model --run /home/siddh/code/ilsb-92/runs/20261128T185626Z-lpb-smoke || exit 1
done
echo "end $(date -u +%FT%TZ)"
# Step 2 threshold, from commit 93869f6 on the same run directory:
# /home/siddh/code/ilsb-dp-envs/lerobot-e36045c/bin/python tools/pusht_lpb/lpb.py threshold --train <train root above> --checkpoint <checkpoint above> --run /home/siddh/code/ilsb-92/runs/20261128T185626Z-lpb-smoke
