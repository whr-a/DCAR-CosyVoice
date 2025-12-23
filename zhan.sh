gpus=1
cpus=$((gpus * 6))
mem=$((cpus * 4))G

vc submit -p pdgpu-4090 -i docker.v2.aispeech.com/sjtu/sjtu_yukai-hrw-cosyvoice:vhack1\
    -c $cpus -m $mem -g $gpus -n 1 -j test \
    --cmd "python3 /hpc_stor03/sjtu_home/haoran.wang/Work/t5-transformers/phn2text/zhan.py"