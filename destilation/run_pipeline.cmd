@echo off
REM Roda o pipeline completo em sequencia, com log em checkpoints_v2\pipeline.log
REM Uso: run_pipeline.cmd            (do zero)
REM      run_pipeline.cmd --resume   (retoma o fine-tuning do professor)
REM      run_pipeline.cmd --student  (professor pronto: começa pela destilação)
cd /d %~dp0
if not exist checkpoints_v2 mkdir checkpoints_v2
set LOG=checkpoints_v2\pipeline.log

if "%1"=="--student" goto :student
echo [pipeline] %date% %time% - professor >> %LOG%
python -u -X utf8 train_teacher.py %1 >> %LOG% 2>&1 || goto :fail

:student
echo [pipeline] %date% %time% - aluno >> %LOG%
python -u -X utf8 distill_student.py >> %LOG% 2>&1 || goto :fail
echo [pipeline] %date% %time% - avaliacao >> %LOG%
python -u -X utf8 evaluate.py >> %LOG% 2>&1 || goto :fail
echo [pipeline] %date% %time% - tflite >> %LOG%
python -u -X utf8 convert_tflite.py >> %LOG% 2>&1 || goto :fail
echo [pipeline] %date% %time% - CONCLUIDO >> %LOG%
exit /b 0

:fail
echo [pipeline] %date% %time% - FALHOU >> %LOG%
exit /b 1
