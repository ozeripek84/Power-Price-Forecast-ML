// Runs web/model.json in the browser. No libraries, no network, nothing is sent anywhere.
// predict(model, day) returns 24 rows of [low, middle, high] in EUR/MWh, the same as powerprice/webmodel.py.

function walk(nodes, row) {
  let n = nodes[0];
  while (n.length > 1) n = nodes[row[n[0]] <= n[1] ? n[2] : n[3]];
  return n[0];
}

export function predict(model, day) {
  return Array.from({ length: 24 }, (_, hour) => {
    const row = model.features.map((f) => (f === "hour" ? hour : day[f]));
    const [low, middle, high] = Object.values(model.trees)
      .map((trees) => trees.reduce((sum, t) => sum + walk(t, row), 0) + day.price_week)
      .sort((a, b) => a - b);
    return [low - model.widen, middle, high + model.widen];
  });
}

// Names of the inputs that lie outside anything the model has seen.
export function outside(model, day) {
  return Object.keys(model.limits).filter((k) => day[k] < model.limits[k][0] || day[k] > model.limits[k][2]);
}
