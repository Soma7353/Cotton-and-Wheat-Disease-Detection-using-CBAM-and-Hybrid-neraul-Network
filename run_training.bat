@echo off
cd C:\Users\somas\Desktop\crop-leaf-disease

echo Running cotton rbnet
python -m training.train --crop cotton --model rbnet --epochs 25 --lr 5e-5

echo Running cotton rbnet_hybrid
python -m training.train --crop cotton --model rbnet_hybrid --epochs 25 --lr 5e-5

echo Running cotton rbnet_cbam
python -m training.train --crop cotton --model rbnet_cbam --epochs 25 --lr 5e-5

echo Running cotton rbnet_cbam_hybrid
python -m training.train --crop cotton --model rbnet_cbam_hybrid --epochs 25 --lr 5e-5


