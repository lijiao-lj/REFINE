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

Table 2. Query-Induced Operator Drift. D<sub>T</sub> and D<sub>C</sub> denote relative drift in the temporal and cross-variable propagation operators. ↓ indicates that lower values correspond to more stable operators. Supplementary results are averaged over windows unless marked as entity macro-averages. A dash indicates an unreported value.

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
      <td align="right">12.360%</td><td align="right">4.608%</td>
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

Table 4. Detection Performance Under Training-Set Contamination. Bold entries reproduce the main-paper REFINE results at 0% contamination. All other entries come from the supplementary experiment. Changes attributable to contamination should be calculated using the 0% measurement from the same experimental run.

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



