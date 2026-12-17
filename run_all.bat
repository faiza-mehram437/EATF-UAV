@echo off
REM ==== EATF on CPU (Windows). Edit the two paths below. ====
REM DATA_ROOT = folder that contains VisDrone2019-DET-train and VisDrone2019-DET-val
set DATA_ROOT=C:\path\to\VisDrone
set WEIGHTS=C:\path\to\resnet50-11ad3fa6.pth
set PROFILE=paper_det_norm

python run_features_attacks.py --data_root "%DATA_ROOT%" --out outputs_%PROFILE% --profile %PROFILE% --weights "%WEIGHTS%"
if errorlevel 1 goto :fail
python run_seeds.py --out outputs_%PROFILE% --seeds 42 123 456 789 1000
if errorlevel 1 goto :fail
python aggregate.py --out outputs_%PROFILE%
python analysis\results_at_fixed_tau.py outputs_%PROFILE%
echo DONE. Open outputs_%PROFILE%\RESULTS.md
goto :eof
:fail
echo A step failed. Re-run this file: finished work is cached and will be skipped.
