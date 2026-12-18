set terminal postscript eps enhanced color solid colortext font "Times-Roman, 18"
set output 'fig4_watermark_and_localization.eps'
set multiplot layout 1,2

set style line 1 lt 1 lw 2 pt 7 linecolor rgb "blue"
set style line 2 lt 2 lw 2 pt 5 linecolor rgb "red"
set style line 3 lt 1 lw 2 pt 9 linecolor rgb "#006400"
set grid xtics ytics lc rgb "black" lw 1.2 lt 0

set title "(a) Block-Size Speed vs. 16x16 IoU" font "Times-Roman, 18"
set xlabel "Watermark Block Grid" font "Times-Roman, 16"
set ylabel "Latency (ms)" font "Times-Roman, 16"
set y2label "16x16 Aligned IoU" font "Times-Roman, 16"
set y2tics
set ytics nomirror
set yrange [0:330]
set y2range [0:1.15]
set key out center top horiz font "Times-Roman, 14"
plot 'fig4_watermark_and_localization.dat' index 0 using 2:xtic(1) with linespoints ls 1 title "Embed (ms)", \
     '' index 0 using 3 with linespoints ls 2 title "Verify (ms)", \
     '' index 0 using 4 axis x1y2 with linespoints ls 3 title "16x16 IoU"

unset y2tics
unset y2label
set title "(b) Unaligned Tamper Localization" font "Times-Roman, 18"
set xlabel "Forged Patch Dimension (px)" font "Times-Roman, 16"
set ylabel "Spatial Localization Score" font "Times-Roman, 16"
set yrange [0.4:1.05]
set key out center top horiz font "Times-Roman, 14"
plot 'fig4_watermark_and_localization.dat' index 1 using 2:xtic(1) with linespoints ls 1 title "Mean IoU", \
     '' index 1 using 3 with linespoints ls 3 title "Mean Dice"

unset multiplot
