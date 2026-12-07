# The pinned AZURE2 image of containers/azure2.Dockerfile with one change: its
# output files carry 16 significant digits instead of 5.
#
# As shipped, EData.cpp writes cross sections *and energies* with
# `out.precision(4)`, so any comparison against them stops at about 5e-5. Only
# number formatting is patched -- the precision and column width of EData.cpp's
# writers and of CNuc.cpp's reduced widths; the physics code is the image's own
# checkout, rebuilt with its own configuration (/workspace/app/build/AZURE2). Used for the fold fixtures
# (fixtures/azure2/fold_*), see docs/azure2-oracle.md.

FROM skowrons/azure2@sha256:fdcbf24759daaff81d5480af5ad97e864b72f2af4c13931b5e153d48018e9ac3

ENV LD_LIBRARY_PATH=/workspace/app/install/root/lib
RUN cd /workspace/app/src/AZURE2 \
    && test "$(grep -c 'out.precision(4)' src/EData.cpp)" = 3 \
    && sed -i 's/out\.precision(4)/out.precision(15)/; s/setw(13)/setw(24)/g' src/EData.cpp \
    && sed -i 's/out\.precision(6)/out.precision(15)/' src/CNuc.cpp \
    && make -C /workspace/app/build/AZURE2 -j2 install
WORKDIR /work
