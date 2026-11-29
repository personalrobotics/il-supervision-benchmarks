# The #88 IGHA* PushT adapter check on siddh: bash tools/igha_pusht/command.sh RUN_DIR
# Run as: bash tools/igha_pusht/command.sh ~/code/ilsb-88-igha/runs/20261129T040323Z-igha-check (from 6e288d8, clean)
set -u
RUN=$1; M=$HOME/code/ilsb-m2
PY=$M/envs/ighastar-34241b13/bin/python
ROOT=$M/src/IGHAStar-78c81b2
export PATH=$M/envs/ighastar-34241b13/bin:/usr/local/bin:/usr/bin:/bin IGHASTAR_SRC_DIR=$ROOT/ighastar/src
export PUSHT_CHIPMUNK_DIR=$M/src/pymunk-sdist/pymunk-6.11.1/Chipmunk2D TORCH_EXTENSIONS_DIR=$M/torch_ext-IGHAStar-78c81b2
export CPATH=$($PY -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")/cmeel.prefix/include OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $RUN
echo "start $(date -u +%FT%TZ) host $(hostname) load $(cut -d' ' -f1-3 /proc/loadavg) commit $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) ighastar $(git -C $ROOT rev-parse HEAD)"
$PY -c "import torch, importlib.metadata as m; print('torch', torch.__version__, 'gym-pusht', m.version('gym-pusht'), 'pymunk', m.version('pymunk'))"
# build the extension once before the rungs run in parallel
$PY -c "import sys; sys.path.insert(0, '$ROOT'); import yaml; from ighastar.scripts.common_utils import create_planner; create_planner(yaml.safe_load(open('$ROOT/examples/standalone/Configs/pusht.yml')), bidirectional=False)" || exit 1
echo "== ladder rungs $(date -u +%FT%TZ)"
for r in "5 0.05" "10 0.1" "15 0.2" "20 0.349"; do set -- $r
  $PY tools/igha_pusht/check.py plan --ighastar $ROOT --run $RUN --name ladder-$1 --box $1 $2 > $RUN/ladder-$1.log 2>&1 &
done
wait
$PY tools/igha_pusht/check.py ladder --run $RUN || exit 1
C=$($PY -c "import json; c = json.load(open('$RUN/ladder.json'))['chosen']; print(int(c[0]) if c else '')")
[ -n "$C" ] || { echo "no rung chosen"; exit 1; }
echo "== determinism ladder-$C, alone $(date -u +%FT%TZ)"
$PY tools/igha_pusht/check.py determinism --ighastar $ROOT --run $RUN --name ladder-$C || exit 1
echo "== replay ladder-$C $(date -u +%FT%TZ)"
$PY tools/igha_pusht/check.py replay --run $RUN --name ladder-$C || exit 1
echo "end $(date -u +%FT%TZ)"
