# Run from this experiment's directory with src checked out at 8f16763d.
set -eu
cd "$(dirname "$0")/src"
test "$(git rev-parse HEAD)" = 8f16763dc3132197ef78996775fc096e8059a009
make -j8 build/engine-tests/attention-sweep build/engine-tests/paged-attention-plan build/engine-tests/production-and-test.metallib build/engine-tests/decode-profile build/splash.metallib
python3 ../variants.py
python3 ../separate.py
bash ../link.sh base
for v in k kv kv-swap separate; do
  if [ "$v" = separate ]; then bash ../compile2.sh "$v"; else bash ../compile.sh "$v"; fi
  bash ../link.sh "$v"
  bash ../testlib.sh "$v"
done
for v in k kv; do bash ../sweep.sh "$v" base "$v" --qsa overlapping --histories 2048,8192,32768,131072 --rows 2048 --lanes 1,4 --verify-rows 1,8,16 --phases both --repeat 16; done
for v in kv-swap kv k; do bash ../sweep.sh "$v-reverse" "$v" base --qsa overlapping --histories 131072,32768,8192,2048 --rows 2048 --lanes 1 --verify-rows 8,16 --phases both --repeat 24; done
bash ../extra.sh
python3 ../stats.py k kv kv-swap-reverse kv-reverse k-reverse separate swap-index swap-located
if [ -n "${MODEL_ROOT:-}" ]; then
  bash ../make_pair.sh
  bash ../real.sh > ../results/real.log
  python3 ../model_stats.py
fi
if [ -n "${MODEL_ROOT:-}" ]; then
  bash ../long.sh > ../results/long.log
  python3 ../long_stats.py
  python3 ../report.py
fi
bash ../focused.sh
