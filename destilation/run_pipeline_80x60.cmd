@echo off
REM Pipeline da variante 80x60 (comparacao com Donskoy et al., 2025):
REM recortes 4:3 -> professor -> aluno (destilacao) -> avaliacao -> TFLite.
REM Usa data\crops_4x3 e checkpoints_80x60; nao toca no modelo 96x96.
REM Log em checkpoints_80x60\pipeline.log
REM Uso: run_pipeline_80x60.cmd            (do zero; gera os recortes se faltarem)
REM      run_pipeline_80x60.cmd --resume   (retoma o fine-tuning do professor)
REM      run_pipeline_80x60.cmd --student  (professor pronto: comeca pela destilacao)
cd /d %~dp0
set INPUT_VARIANT=80x60
if not exist checkpoints_80x60 mkdir checkpoints_80x60
set LOG=checkpoints_80x60\pipeline.log

if exist ..\data\crops_4x3\index.csv goto :teacher
echo [pipeline] %date% %time% - recortes 4:3 >> %LOG%
python -u -X utf8 prepare_crops.py >> %LOG% 2>&1 || goto :fail

:teacher
if "%1"=="--student" goto :student
if "%1"=="--student-resume" goto :student
echo [pipeline] %date% %time% - professor >> %LOG%
python -u -X utf8 train_teacher.py %1 >> %LOG% 2>&1 || goto :fail

:student
echo [pipeline] %date% %time% - aluno >> %LOG%
if "%1"=="--student-resume" (
    python -u -X utf8 distill_student.py --resume >> %LOG% 2>&1 || goto :fail
) else (
    python -u -X utf8 distill_student.py >> %LOG% 2>&1 || goto :fail
)
echo [pipeline] %date% %time% - avaliacao >> %LOG%
python -u -X utf8 evaluate.py >> %LOG% 2>&1 || goto :fail
echo [pipeline] %date% %time% - tflite >> %LOG%
python -u -X utf8 convert_tflite.py >> %LOG% 2>&1 || goto :fail
echo [pipeline] %date% %time% - CONCLUIDO >> %LOG%
exit /b 0

:fail
echo [pipeline] %date% %time% - FALHOU >> %LOG%
exit /b 1
