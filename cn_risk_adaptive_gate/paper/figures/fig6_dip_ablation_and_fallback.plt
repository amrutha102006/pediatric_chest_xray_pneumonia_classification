set terminal postscript eps enhanced color solid colortext font "Times-Roman, 18"
set output 'fig6_dip_ablation_and_fallback.eps'
set multiplot layout 1,2

set grid ytics lc rgb "black" lw 1.2 lt 0
set style data histograms
set style histogram clustered gap 1
set style fill pattern border

set title "(a) Morphological Conditioning Ablation" font "Times-Roman, 18"
set xlabel "DIP Pipeline Stage Configuration" font "Times-Roman, 16"
set ylabel "Score (MCC / Spec)" font "Times-Roman, 16"
set y2label "NORMAL2- FPR (%)" font "Times-Roman, 16"
set y2tics
set ytics nomirror
set yrange [0.50:1.00]
set y2range [0:58]
set xtics rotate by -22
set key out center top horiz font "Times-Roman, 13"
plot 'fig6_dip_ablation_and_fallback.dat' index 0 using 2:xtic(1) title "Test MCC" fs pattern 9 lc rgb "#006400", \
     '' index 0 using 4 axis x1y2 title "NORMAL2- FPR (%)" fs pattern 4 lc rgb "red"

set title "(b) Whiteout Fallback Policy Trade-off" font "Times-Roman, 18"
set xlabel "Fallback Outside Attenuation" font "Times-Roman, 16"
set xtics rotate by 0
set key out center top horiz font "Times-Roman, 13"
plot 'fig6_dip_ablation_and_fallback.dat' index 1 using 2:xtic(1) title "Test MCC" fs pattern 9 lc rgb "blue", \
     '' index 1 using 4 title "Specificity" fs pattern 2 lc rgb "#006400", \
     '' index 1 using 5 axis x1y2 title "NORMAL2- FPR (%)" fs pattern 4 lc rgb "red"

unset multiplot
