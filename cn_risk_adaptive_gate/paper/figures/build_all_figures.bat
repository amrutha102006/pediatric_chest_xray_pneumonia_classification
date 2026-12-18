@echo off
for %%f in (fig*.plt) do (
  gnuplot "%%f"
  epstopdf "%%~nf.eps"
)
