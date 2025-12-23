cpus=80
mem=$((cpus * 10))G

vc submit -p pdcpu -i docker.v2.aispeech.com/sjtu/sjtu_yukai-hrw-cosyvoice:v1.0 \
    -c $cpus -m $mem -n 1 -j cosy2 \
    --cmd "python3 /hpc_stor03/sjtu_home/haoran.wang/Work/t5-transformers/phn2text/zhan.py"