set -e

# ========= Arguments ===========
wav_scp=$1
log_file=$2

# optional arguments
utt2prompt=$3
utt2spk=$4
ref_scp=$5

if [ -z $log_file ]; then
    log_file=log.txt
fi
if [ -z $utt2prompt ]; then
    utt2prompt=/hpc_stor03/sjtu_home/yiwei.guo/tools/resemblyzer/compute_prompt/data/libritts_testsetB/utt2prompt
fi
if [ -z $utt2spk ]; then
    utt2spk=/hpc_stor03/sjtu_home/yiwei.guo/tools/resemblyzer/compute_prompt/data/libritts_testsetB/utt2spk 
fi
if [ -z $ref_scp ]; then
    ref_scp=/hpc_stor03/sjtu_home/yiwei.guo/tools/resemblyzer/compute_prompt/data/libritts_testsetB/wav.scp 
fi

# perform sox norm and downsampling. Assume utt has no "/" contained (not the case for libriheavy)
tmpdir=`mktemp -d tmp_XXXX`
echo "performing sox downsampling and norm in dir $tmpdir"
cat $wav_scp | awk -v tmp="$tmpdir" '{print "sox " $2 " --norm -r 16000 " tmp "/" $1 ".wav"}' | bash
cat $wav_scp | awk -v pwd="$PWD" -v tmp="$tmpdir" '{print $1 " " pwd "/" tmp "/" $1 ".wav"}' > $tmpdir/wav.scp
# exit

docker run -ti -w $PWD -e CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES --cpus=16 \
    --rm \
    docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-resemblyzer:v1.0 \
    bash -c "python /hpc_stor03/sjtu_home/yiwei.guo/tools/resemblyzer/compute_prompt/SECS.py $tmpdir/wav.scp $utt2prompt $utt2spk $ref_scp > $log_file"

rm -rf $tmpdir
