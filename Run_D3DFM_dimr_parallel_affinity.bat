REM Prevent OpenMP threading clashes
set OMP_NUM_THREADS=1

REM Turn on Intel MPI Pinning
set I_MPI_PIN=1

REM Define exactly which cores to use (comma-separated or a range)
set I_MPI_PIN_PROCESSOR_LIST=0-7

call "C:\Program Files\Deltares\Delft3D FM Suite 2026.01 HMWQ\plugins\DeltaShell.Dimr\kernels\x64\bin\run_dimr_parallel.bat" 8 DDR.xml 

pause