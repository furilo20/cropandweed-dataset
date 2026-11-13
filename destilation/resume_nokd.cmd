@echo off
REM Retoma a ablação (aluno sem destilação) de onde parou.
REM A saída é ACRESCENTADA ao mesmo log: checkpoints_v2\student_nokd.log
cd /d "%~dp0"
echo. >> checkpoints_v2\student_nokd.log
echo ===== RESUME %DATE% %TIME% ===== >> checkpoints_v2\student_nokd.log
python -u -X utf8 distill_student.py --no-kd --resume >> checkpoints_v2\student_nokd.log 2>&1
