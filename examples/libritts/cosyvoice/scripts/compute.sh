set -e
make_absolute_path() {
    case "$1" in
        /*)
            echo "$1"
            ;;
        *)
            echo "$(pwd)/$1"
            ;;
    esac
}

# ========= Arguments ===========
wav_scp=$1
log_file=$2
gt_text=$3

if [ -z $CUDA_VISIBLE_DEVICES ]; then
    visible_devices=0,1,2,3
else
    visible_devices=$CUDA_VISIBLE_DEVICES
fi

tmpdir=`mktemp -d nemoasr_XXXX`
this_dir=/hpc_stor03/sjtu_home/yiwei.guo/tools/nemo/egs/en_wer

if [ -z $gt_text ]; then
    gt_text=$this_dir/data/libritts_testsetB/text
fi
if [ -z $log_file ]; then
    log_file=log.txt
fi

image=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-nemo:v1.23.0
# image=docker.v2.aispeech.com/sjtu/sjtu_yukai-yiweiguo-nemo:v2.0.0rc0

docker run --cpus=16 -ti -w $PWD -e CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES \
    --rm \
    $image \
    bash -c """CUDA_VISIBLE_DEVICES=$visible_devices
    python $this_dir/decode.py $wav_scp $tmpdir && \
    python $this_dir/WER.py $wav_scp $gt_text $tmpdir > $log_file
    """
rm -rf $tmpdir

