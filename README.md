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

Bold indicates the best result and underlining indicates the second-best result in each column. Tied scores share the same rank.
