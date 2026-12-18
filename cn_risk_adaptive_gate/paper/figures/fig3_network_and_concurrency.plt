set terminal postscript eps enhanced color solid colortext font "Times-Roman, 18"
set output 'fig3_network_and_concurrency.eps'
set multiplot layout 1,2

set style line 1 lt 1 lw 2 pt 7 linecolor rgb "blue"
set style line 2 lt 2 lw 2 pt 5 linecolor rgb "red"
set style line 3 lt 3 lw 2 pt 9 linecolor rgb "#006400"
set grid xtics ytics lc rgb "black" lw 1.2 lt 0

set title "(a) Emulated Network QoS Breakdown" font "Times-Roman, 18"
set xlabel "Network Profile (LAN to Poor WAN)" font "Times-Roman, 16"
set ylabel "End-to-End Latency (ms)" font "Times-Roman, 16"
set style data histograms
set style histogram rowstacked
set style fill pattern border
set yrange [0:2450]
set key out center top horiz font "Times-Roman, 14"
plot 'fig3_network_and_concurrency.dat' index 0 using 3:xtic(1) title "Gate Proc (ms)" fs pattern 9 ls 3, \
     '' index 0 using 2 title "Channel TX+RTT (ms)" fs pattern 4 ls 2

unset style histogram
set style data linespoints
set title "(b) Concurrent Sender Scalability (256x256)" font "Times-Roman, 18"
set xlabel "Concurrent Senders" font "Times-Roman, 16"
set ylabel "Throughput (scans/s)" font "Times-Roman, 16"
set y2label "Latency (ms)" font "Times-Roman, 16"
set y2tics
set ytics nomirror
set yrange [0:52]
set y2range [0:1500]
set key out center top horiz font "Times-Roman, 14"
plot 'fig3_network_and_concurrency.dat' index 1 using 1:2 with linespoints ls 3 title "Throughput", \
     '' index 1 using 1:3 axis x1y2 with linespoints ls 1 title "Mean Lat", \
     '' index 1 using 1:4 axis x1y2 with linespoints ls 2 title "P95 Lat"

unset multiplot
