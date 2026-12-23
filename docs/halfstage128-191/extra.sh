set -eu
bash ../sweep.sh separate base separate --qsa overlapping --histories 2048,8192,32768,131072 --rows 2048 --lanes 1 --verify-rows 8,16 --repeat 24
bash ../sweep.sh swap-index base kv-swap --qsa indexer --histories 2048,8192,32768,131072 --rows 2048 --lanes 1 --verify-rows 8,16 --repeat 20
bash ../sweep.sh swap-located base kv-swap --qsa overlapping --histories 8192,32768 --lanes 1,4 --verify-rows 1,8,16 --phases verify --located --repeat 20
