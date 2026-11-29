cd ~/code/ilsb-88-pc
echo "start $(date -u +%FT%TZ) host $(hostname) load $(cut -d' ' -f1-3 /proc/loadavg) commit $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
for c in run replay restore competence; do echo "== $c $(date -u +%FT%TZ)"; /home/siddh/code/ilsb-m2/envs/maniskill-3.0.1/bin/python tools/maniskill_pickcube/check.py $c --expert /home/siddh/code/ilsb-m2/data/maniskill-demos-d674485bbffdd533914e52d272fdda34c0515608/x/PickCube-v1/PickCube-v1/rl/ppo_pd_ee_delta_pos_ckpt.pt --run /home/siddh/code/ilsb-88-pc/runs/20261128T212126Z-pickcube-fresh-check; echo "$c exit=$?"; done
echo "end $(date -u +%FT%TZ)"
