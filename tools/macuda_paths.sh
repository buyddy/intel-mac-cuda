# Paths shared by the engine build scripts. REPO is the parent of tools/.
if [ -f "$REPO/cuda-shim/Makefile" ]; then
  MACUDA_SRC=$REPO
  FW_PROTO=$REPO/fw_proto.h
else
  MACUDA_SRC=$REPO/vendor/macuda
  FW_PROTO=$REPO/driver/fw-server/fw_proto.h
fi
