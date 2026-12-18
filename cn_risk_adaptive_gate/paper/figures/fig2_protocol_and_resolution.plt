set terminal postscript eps enhanced color solid colortext font "Times-Roman, 18"
set output 'fig2_protocol_and_resolution.eps'
set multiplot layout 1,2 title ""

set style line 1 lt 1 lw 2 pt 7 linecolor rgb "red"
set style line 2 lt 2 lw 2 pt 5 linecolor rgb "blue"
set style line 3 lt 1 lw 2 pt 9 linecolor rgb "#006400"
set grid ytics lc rgb "black" lw 1.2 lt 0
set style data histograms
set style histogram clustered gap 1
set style fill pattern border

set title "(a) Wire Overhead & Serialize+TX Latency" font "Times-Roman, 18"
set xlabel "Wire Protocol Format" font "Times-Roman, 16"
set ylabel "Overhead vs. Watermarked PNG (%)" font "Times-Roman, 16"
set y2label "Mean Serialize+TX (ms)" font "Times-Roman, 16"
set ytics nomirror
set y2tics
set yrange [0:38]
set y2range [0:48]
set key out center top horiz font "Times-Roman, 14"
plot 'fig2_protocol_and_resolution.dat' index 0 using 2:xtic(1) title "Overhead (%)" fs pattern 4 ls 1, \
     '' index 0 using 3 axis x1y2 title "Latency (ms)" fs pattern 2 ls 2

unset y2tics
unset y2label
set title "(b) Multi-Resolution Gate Processing Latency" font "Times-Roman, 18"
set xlabel "Radiograph Spatial Resolution" font "Times-Roman, 16"
set ylabel "Gate Processing Latency (ms)" font "Times-Roman, 16"
set yrange [0:2150]
set key out center top horiz font "Times-Roman, 14"
plot 'fig2_protocol_and_resolution.dat' index 1 using 2:xtic(1) title "Mean (ms)" fs pattern 9 ls 3, \
     '' index 1 using 3 title "P95 (ms)" fs pattern 5 ls 1

unset multiplot
