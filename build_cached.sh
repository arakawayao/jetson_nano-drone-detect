set -e; name=$1
case "$name" in ir|rgb|mixed) ;; *) exit 2 ;; esac
cd "$(dirname "$0")"
umask 077
test ! -e "models/$name.engine"
sha256sum "models/$name.onnx"
build=$(mktemp -d "models/build_${name}_XXXXX")
/usr/src/tensorrt/bin/trtexec --onnx="models/$name.onnx" --noTF32 --workspace=1024 --timingCacheFile=models/paired.cache --buildOnly --saveEngine="$build/net.engine"
test -s "$build/net.engine"
ln "$build/net.engine" "models/$name.engine"
echo "BUILT $name"
