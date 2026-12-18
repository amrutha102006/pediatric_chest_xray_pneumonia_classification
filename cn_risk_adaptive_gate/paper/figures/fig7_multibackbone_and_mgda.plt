set terminal postscript eps enhanced color solid colortext font "Times-Roman, 18"
set output 'fig7_multibackbone_and_mgda.eps'
set multiplot layout 1,2

set grid xtics ytics lc rgb "black" lw 1.2 lt 0
set style data histograms
set style histogram clustered gap 1
set style fill pattern border

set title "(a) Multi-Backbone Test MCC & MGDA" font "Times-Roman, 18"
set xlabel "Backbone Architecture" font "Times-Roman, 16"
set ylabel "Held-Out Test MCC (n=624)" font "Times-Roman, 16"
set yrange [0.55:0.95]
set key out center top horiz font "Times-Roman, 13"
plot 'fig7_multibackbone_and_mgda.dat' index 0 using 2:xtic(1) title "Letterbox" fs pattern 1 lc rgb "gray", \
     '' index 0 using 3 title "Fixed M1" fs pattern 2 lc rgb "blue", \
     '' index 0 using 4 title "Adaptive-M1 v2" fs pattern 9 lc rgb "#006400", \
     '' index 0 using 5 title "EMA-MGDA" fs pattern 4 lc rgb "red"

unset style histogram
set style data linespoints
set style line 1 lt 1 lw 2 pt 7 linecolor rgb "red"
set style line 2 lt 2 lw 2 pt 5 linecolor rgb "blue"
set style line 3 lt 1 lw 2 pt 9 linecolor rgb "#006400"
set title "(b) MGDA Weight Alpha Trajectory" font "Times-Roman, 18"
set xlabel "Training Epoch" font "Times-Roman, 16"
set ylabel "Mean WCE Gradient Weight" font "Times-Roman, 16"
set yrange [0:1.0]
plot 'fig7_multibackbone_and_mgda.dat' index 1 using 1:2 with linespoints ls 1 title "Raw MGDA", \
     '' index 1 using 1:3 with linespoints ls 2 title "EMA ResNet50", \
     '' index 1 using 1:4 with linespoints ls 3 title "EMA DenseNet121"

unset multiplot
