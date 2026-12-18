set terminal postscript eps enhanced color solid colortext font "Times-Roman, 20"
set output 'fig8_clinical_protection_impact.eps'
set size 0.85,0.85
set grid ytics lc rgb "black" lw 1.2 lt 0
set style data histograms
set style histogram clustered gap 1
set style fill pattern border

set title "End-to-End DenseNet-121 Impact (624/624 Tampered Blocked by Gate)" font "Times-Roman, 18"
set xlabel "Input Evaluation Stream (n=624 Held-Out Scans)" font "Times-Roman, 16"
set ylabel "Diagnostic Score (theta* = 0.08)" font "Times-Roman, 16"
set yrange [0.60:1.05]
set key out center top horiz font "Times-Roman, 14"
plot 'fig8_clinical_protection_impact.dat' index 0 using 2:xtic(1) title "Accuracy" fs pattern 1 lc rgb "blue", \
     '' index 0 using 3 title "Sensitivity" fs pattern 9 lc rgb "#006400", \
     '' index 0 using 4 title "Specificity" fs pattern 2 lc rgb "#7570B3", \
     '' index 0 using 5 title "MCC" fs pattern 4 lc rgb "#D97724"
