mkdir -p ../mist_experiments/data/misted_style && \
find outputs -maxdepth 1 -type d -name "misted_*" -exec sh -c 'cp -r "$1"/* mist_experiments/data/misted_style/ 2>/dev/null' _ {} \;

mkdir -p ../mist_experiments/data/misted_enhance_style && \
find outputs -maxdepth 1 -type d -name "misted_enhance_*" -exec sh -c 'cp -r "$1"/* mist_experiments/data/misted_enhance_style/ 2>/dev/null ' _ {} \;
