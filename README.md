Table 1. Frozen and Dynamic Hypergraphs vs Fixed Graphs

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th colspan="2" align="center">SMD</th>
      <th colspan="2" align="center">MSL</th>
      <th colspan="2" align="center">PSM</th>
      <th colspan="2" align="center">SMAP</th>
    </tr>
    <tr>
      <th>VUS-ROC</th><th>VUS-PR</th>
      <th>VUS-ROC</th><th>VUS-PR</th>
      <th>VUS-ROC</th><th>VUS-PR</th>
      <th>VUS-ROC</th><th>VUS-PR</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Dynamic hypergraph</td>
      <td align="right">0.875</td><td align="right">0.444</td>
      <td align="right">0.718</td><td align="right">0.274</td>
      <td align="right">0.663</td><td align="right">0.474</td>
      <td align="right"><strong>0.721</strong></td><td align="right">0.323</td>
    </tr>
    <tr>
      <td>Fixed Pearson graph</td>
      <td align="right"><ins>0.896</ins></td><td align="right"><ins>0.488</ins></td>
      <td align="right">0.733</td><td align="right"><ins>0.324</ins></td>
      <td align="right"><ins>0.680</ins></td><td align="right"><ins>0.507</ins></td>
      <td align="right"><ins>0.700</ins></td><td align="right"><ins>0.339</ins></td>
    </tr>
    <tr>
      <td>Fixed Top-k graph</td>
      <td align="right">0.889</td><td align="right">0.476</td>
      <td align="right"><ins>0.735</ins></td><td align="right">0.322</td>
      <td align="right">0.679</td><td align="right">0.496</td>
      <td align="right"><ins>0.700</ins></td><td align="right"><ins>0.339</ins></td>
    </tr>
    <tr>
      <td><strong>Frozen hypergraph (REFINE)</strong></td>
      <td align="right"><strong>0.903</strong></td><td align="right"><strong>0.493</strong></td>
      <td align="right"><strong>0.745</strong></td><td align="right"><strong>0.328</strong></td>
      <td align="right"><strong>0.705</strong></td><td align="right"><strong>0.539</strong></td>
      <td align="right">0.696</td><td align="right"><strong>0.340</strong></td>
    </tr>
  </tbody>
</table>

Table 2. Query-Induced Operator Drift. D<sub>T</sub> and D<sub>C</sub> denote relative drift in the temporal and cross-variable propagation operators. ↓ indicates that lower values correspond to more stable operators. 
<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Dataset</th>
      <th colspan="2" align="center">Temporal drift (D<sub>T</sub>)</th>
      <th colspan="2" align="center">Cross-variable drift (D<sub>C</sub>)</th>
      <th colspan="2" align="center">Dynamic drift (entity macro-average)</th>
    </tr>
    <tr>
      <th>Frozen ↓</th><th>Dynamic ↓</th>
      <th>Frozen ↓</th><th>Dynamic ↓</th>
      <th>D<sub>T</sub> ↓</th><th>D<sub>C</sub> ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>SMD</td>
      <td align="right">0.000%</td><td align="right">12.700%</td>
      <td align="right">0.000%</td><td align="right">4.608%</td>
      <td align="right">12.7000%</td><td align="right">4.608%</td>
    </tr>
    <tr>
      <td>MSL</td>
      <td align="right">0.000%</td><td align="right">6.267%</td>
      <td align="right">0.000%</td><td align="right">0.586%</td>
      <td align="right">6.583%</td><td align="right">0.598%</td>
    </tr>
    <tr>
      <td>PSM</td>
      <td align="right">0.000%</td><td align="right">11.680%</td>
      <td align="right">0.000%</td><td align="right">5.290%</td>
      <td align="right">11.680%</td><td align="right">5.290%</td>
    </tr>
    <tr>
      <td>SMAP</td>
      <td align="right">0.000%</td><td align="right">5.011%</td>
      <td align="right">0.000%</td><td align="right">1.236%</td>
      <td align="right">4.919%</td><td align="right">1.141%</td>
    </tr>
  </tbody>
</table>

Table 3. Detection Performance Under Training-Set Contamination. 
<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Contamination</th>
      <th rowspan="2" align="left">Method</th>
      <th colspan="2" align="center">SMD</th>
      <th colspan="2" align="center">MSL</th>
      <th colspan="2" align="center">PSM</th>
      <th colspan="2" align="center">SMAP</th>
    </tr>
    <tr>
      <th>VUS-ROC ↑</th><th>VUS-PR ↑</th>
      <th>VUS-ROC ↑</th><th>VUS-PR ↑</th>
      <th>VUS-ROC ↑</th><th>VUS-PR ↑</th>
      <th>VUS-ROC ↑</th><th>VUS-PR ↑</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2">0%</td>
      <td>REFINE</td>
      <td align="right"><strong>0.903</strong></td><td align="right"><strong>0.493</strong></td>
      <td align="right"><strong>0.745</strong></td><td align="right"><strong>0.328</strong></td>
      <td align="right"><strong>0.705</strong></td><td align="right"><strong>0.539</strong></td>
      <td align="right"><strong>0.696</strong></td><td align="right"><strong>0.340</strong></td>
    </tr>
    <tr>
      <td>Dynamic hypergraph</td>
      <td align="right">0.875</td><td align="right">0.444</td>
      <td align="right">0.718</td><td align="right">0.274</td>
      <td align="right">0.663</td><td align="right">0.474</td>
      <td align="right">0.721</td><td align="right">0.323</td>
    </tr>
    <tr>
      <td rowspan="2">1%</td>
      <td>REFINE</td>
      <td align="right">0.897</td><td align="right">0.484</td>
      <td align="right">0.742</td><td align="right">0.318</td>
      <td align="right">0.683</td><td align="right">0.503</td>
      <td align="right">0.692</td><td align="right">0.330</td>
    </tr>
    <tr>
      <td>Dynamic hypergraph</td>
      <td align="right">0.880</td><td align="right">0.446</td>
      <td align="right">0.726</td><td align="right">0.265</td>
      <td align="right">0.668</td><td align="right">0.473</td>
      <td align="right">0.702</td><td align="right">0.308</td>
    </tr>
    <tr>
      <td rowspan="2">5%</td>
      <td>REFINE</td>
      <td align="right">0.895</td><td align="right">0.474</td>
      <td align="right">0.744</td><td align="right">0.297</td>
      <td align="right">0.695</td><td align="right">0.512</td>
      <td align="right">0.685</td><td align="right">0.309</td>
    </tr>
    <tr>
      <td>Dynamic hypergraph</td>
      <td align="right">0.867</td><td align="right">0.406</td>
      <td align="right">0.726</td><td align="right">0.263</td>
      <td align="right">0.674</td><td align="right">0.471</td>
      <td align="right">0.697</td><td align="right">0.281</td>
    </tr>
    <tr>
      <td rowspan="2">10%</td>
      <td>REFINE</td>
      <td align="right">0.893</td><td align="right">0.472</td>
      <td align="right">0.704</td><td align="right">0.218</td>
      <td align="right">0.694</td><td align="right">0.514</td>
      <td align="right">0.673</td><td align="right">0.292</td>
    </tr>
    <tr>
      <td>Dynamic hypergraph</td>
      <td align="right">0.867</td><td align="right">0.404</td>
      <td align="right">0.691</td><td align="right">0.211</td>
      <td align="right">0.675</td><td align="right">0.474</td>
      <td align="right">0.684</td><td align="right">0.243</td>
    </tr>
  </tbody>
</table>

Table 4. Paired Scoring With Frozen and Dynamic References Using the Same Checkpoint

A. Score gaps and paired outcomes.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Dataset</th>
      <th rowspan="2" align="right">Window pairs</th>
      <th colspan="3" align="center">Window-average score gap</th>
      <th align="center">Entity macro-average</th>
      <th rowspan="2" align="right">Pairs favoring Frozen</th>
    </tr>
    <tr>
      <th align="right">Frozen</th>
      <th align="right">Dynamic</th>
      <th align="right">Frozen − Dynamic</th>
      <th align="right">Absolute gap difference</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th scope="row" align="left">SMD</th>
      <td align="right">7,115</td>
      <td align="right">0.065</td>
      <td align="right">0.058</td>
      <td align="right"><strong>+0.007</strong></td>
      <td align="right">+0.007</td>
      <td align="right">54.111%</td>
    </tr>
    <tr>
      <th scope="row" align="left">MSL</th>
      <td align="right">795</td>
      <td align="right">19.477</td>
      <td align="right">18.392</td>
      <td align="right"><strong>+1.085</strong></td>
      <td align="right">+6.014</td>
      <td align="right">48.931%</td>
    </tr>
    <tr>
      <th scope="row" align="left">PSM</th>
      <td align="right">384</td>
      <td align="right">0.003</td>
      <td align="right">−0.001</td>
      <td align="right"><strong>+0.003</strong></td>
      <td align="right">+0.003</td>
      <td align="right">61.719%</td>
    </tr>
    <tr>
      <th scope="row" align="left">SMAP</th>
      <td align="right">2,245</td>
      <td align="right">87.138</td>
      <td align="right">66.068</td>
      <td align="right"><strong>+21.071</strong></td>
      <td align="right">+46.556</td>
      <td align="right">39.688%</td>
    </tr>
  </tbody>
</table>

B. Mean normal and anomaly scores.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Dataset</th>
      <th colspan="3" align="center">Mean normal score</th>
      <th colspan="3" align="center">Mean anomaly score</th>
    </tr>
    <tr>
      <th align="right">Frozen</th>
      <th align="right">Dynamic</th>
      <th align="right">Difference<br>(Frozen − Dynamic)</th>
      <th align="right">Frozen</th>
      <th align="right">Dynamic</th>
      <th align="right">Difference<br>(Frozen − Dynamic)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th scope="row" align="left">SMD</th>
      <td align="right">1.071</td>
      <td align="right">1.023</td>
      <td align="right">+0.047</td>
      <td align="right">1.136</td>
      <td align="right">1.081</td>
      <td align="right">+0.055</td>
    </tr>
    <tr>
      <th scope="row" align="left">MSL</th>
      <td align="right">149.454</td>
      <td align="right">193.968</td>
      <td align="right">−44.515</td>
      <td align="right">168.931</td>
      <td align="right">212.361</td>
      <td align="right">−43.430</td>
    </tr>
    <tr>
      <th scope="row" align="left">PSM</th>
      <td align="right">0.158</td>
      <td align="right">0.143</td>
      <td align="right">+0.015</td>
      <td align="right">0.160</td>
      <td align="right">0.142</td>
      <td align="right">+0.018</td>
    </tr>
    <tr>
      <th scope="row" align="left">SMAP</th>
      <td align="right">78.753</td>
      <td align="right">70.431</td>
      <td align="right">+8.321</td>
      <td align="right">165.891</td>
      <td align="right">136.499</td>
      <td align="right">+29.392</td>
    </tr>
  </tbody>
</table>

Table 5. Computational Cost of REFINE, CATS, and MSHTrans

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Dataset</th>
      <th rowspan="2" align="left">Model</th>
      <th colspan="2" align="center">Model size per entity</th>
      <th colspan="2" align="center">Inference latency (ms)</th>
      <th colspan="2" align="center">GPU memory (MiB)</th>
    </tr>
    <tr>
      <th>Parameters ↓</th><th>Storage (MiB) ↓</th>
      <th>Median ↓</th><th>P95 ↓</th>
      <th>Peak allocated ↓</th><th>Additional peak ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3">SMD</td>
      <td>REFINE</td>
      <td align="right">108,779</td><td align="right">0.415</td>
      <td align="right">2.429</td><td align="right">3.019</td>
      <td align="right">35.512</td><td align="right">3.063</td>
    </tr>
    <tr>
      <td>CATS</td>
      <td align="right">246,930,368</td><td align="right">941.965</td>
      <td align="right">3.106</td><td align="right">3.152</td>
      <td align="right">952.330</td><td align="right">1.171</td>
    </tr>
    <tr>
      <td>MSHTrans</td>
      <td align="right">258,256</td><td align="right">0.985</td>
      <td align="right">16.488</td><td align="right">18.355</td>
      <td align="right">10.652</td><td align="right">1.428</td>
    </tr>
    <tr>
      <td rowspan="3">MSL</td>
      <td>REFINE</td>
      <td align="right">108,779</td><td align="right">0.415</td>
      <td align="right">2.410</td><td align="right">3.119</td>
      <td align="right">36.410</td><td align="right">3.956</td>
    </tr>
    <tr>
      <td>CATS</td>
      <td align="right">246,931,456</td><td align="right">941.969</td>
      <td align="right">3.118</td><td align="right">3.363</td>
      <td align="right">952.340</td><td align="right">1.171</td>
    </tr>
    <tr>
      <td>MSHTrans</td>
      <td align="right">441,550</td><td align="right">1.684</td>
      <td align="right">17.022</td><td align="right">18.340</td>
      <td align="right">11.537</td><td align="right">1.602</td>
    </tr>
    <tr>
      <td rowspan="3">PSM</td>
      <td>REFINE</td>
      <td align="right">108,779</td><td align="right">0.415</td>
      <td align="right">2.679</td><td align="right">3.295</td>
      <td align="right">34.813</td><td align="right">2.382</td>
    </tr>
    <tr>
      <td>CATS</td>
      <td align="right">15,650,480</td><td align="right">59.702</td>
      <td align="right">1.569</td><td align="right">1.596</td>
      <td align="right">70.306</td><td align="right">1.043</td>
    </tr>
    <tr>
      <td>MSHTrans</td>
      <td align="right">154,360</td><td align="right">0.589</td>
      <td align="right">16.834</td><td align="right">19.224</td>
      <td align="right">10.104</td><td align="right">1.294</td>
    </tr>
    <tr>
      <td rowspan="3">SMAP</td>
      <td>REFINE</td>
      <td align="right">108,779</td><td align="right">0.415</td>
      <td align="right">2.623</td><td align="right">3.992</td>
      <td align="right">34.321</td><td align="right">1.869</td>
    </tr>
    <tr>
      <td>CATS</td>
      <td align="right">101,531,008</td><td align="right">387.310</td>
      <td align="right">2.222</td><td align="right">2.576</td>
      <td align="right">396.588</td><td align="right">1.109</td>
    </tr>
    <tr>
      <td>MSHTrans</td>
      <td align="right">150,328</td><td align="right">0.573</td>
      <td align="right">16.654</td><td align="right">18.351</td>
      <td align="right">9.958</td><td align="right">1.188</td>
    </tr>
  </tbody>
</table>

