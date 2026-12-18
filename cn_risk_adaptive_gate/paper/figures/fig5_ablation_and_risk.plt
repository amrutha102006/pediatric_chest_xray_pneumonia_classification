set terminal postscript eps enhanced color solid colortext font "Times-Roman, 18"
set output 'fig5_ablation_and_risk.eps'
set multiplot layout 1,2

set grid ytics lc rgb "black" lw 1.2 lt 0
set style data histograms
set style histogram clustered gap 1
set style fill pattern border

set title "(a) Gate Component Ablation" font "Times-Roman, 18"
set xlabel "Ablated Configuration" font "Times-Roman, 16"
set ylabel "Rate (%)" font "Times-Roman, 16"
set xtics rotate by -25
set yrange [0:115]
set key out center top horiz font "Times-Roman, 13"
plot 'fig5_ablation_and_risk.dat' index 0 using 2:xtic(1) title "Attack Det (%)" fs pattern 4 lc rgb "blue", \
     '' index 0 using 3 title "Context Esc (%)" fs pattern 2 lc rgb "#D97724"

set title "(b) Fusion Mode Risk Separation" font "Times-Roman, 18"
set xlabel "Operational Stream (n=624 test)" font "Times-Roman, 16"
set ylabel "Mean Fused Risk Score R_fused" font "Times-Roman, 16"
set yrange [0:1.12]
plot 'fig5_ablation_and_risk.dat' index 1 using 2:xtic(1) title "Baseline" fs pattern 1 lc rgb "gray", \
     '' index 1 using 3 title "Additive" fs pattern 2 lc rgb "blue", \
     '' index 1 using 4 title "Multiplicative" fs pattern 4 lc rgb "red", \
     '' index 1 using 5 title "Hybrid" fs pattern 9 lc rgb "#006400"

unset multiplot
