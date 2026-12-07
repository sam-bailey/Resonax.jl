# Re-hosts skowrons/azure2 (Docker Hub), pinned by digest, with the missing
# ROOT/Minuit2 library path fixed so `AZURE2` runs without manual setup.
#
# As shipped, the AZURE2 binary fails immediately with:
#   error while loading shared libraries: libMinuit2.so: cannot open shared object file
# because libMinuit2.so is present but not on the default linker search path.
#
# See docs/azure2-oracle.md for how this was diagnosed, the real (undocumented)
# --no-gui interactive protocol, and a known unresolved crash on the bundled
# example project.

FROM skowrons/azure2@sha256:fdcbf24759daaff81d5480af5ad97e864b72f2af4c13931b5e153d48018e9ac3

ENV LD_LIBRARY_PATH=/workspace/app/install/root/lib
WORKDIR /work
