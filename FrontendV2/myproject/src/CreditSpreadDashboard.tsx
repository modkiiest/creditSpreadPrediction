import React, { useEffect, useMemo, useState } from "react";
import { ChevronRight, Download, RefreshCcw, TrendingDown, TrendingUp, AlertCircle } from "lucide-react";
import {
  Card, CardContent, CardHeader, CardTitle,
} from "./components/ui/card.tsx";
import { Button } from "./components/ui/button.tsx";
import { Input } from "./components/ui/input.tsx";
import { Slider } from "./components/ui/slider.tsx";
import {Table,TableHead,TableHeader,TableRow,TableBody,TableCell} from "./components/ui/Table.tsx";
import { Select, SelectTrigger, SelectContent, SelectItem, SelectValue } from "./components/ui/select.tsx";
import { Badge } from "./components/ui/badge.tsx";
import {
  ResponsiveContainer,Rectangle, CartesianGrid, BarChart, Bar, XAxis, YAxis, Tooltip,
} from "recharts";

/** API base (CRA) */
const API_BASE = import.meta.env.VITE_API_BASE || "";

/* ---------- utils ---------- */
const fmtBps = (x?: number) => (x == null ? "–" : `${x.toFixed(1)} bps`);
const fmtPct = (x?: number) => (x == null ? "–" : `${x.toFixed(2)}%`);
const cls = (...xs: (string | false | null | undefined)[]) => xs.filter(Boolean).join(" ");

async function getJSON<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) throw new Error(`${path} ${res.status}`);
  return res.json();
}
async function postJSON<T>(path: string, body: any): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path} ${res.status}`);
  return res.json();
}
  // Function to get badge color based on signal
  const getSignalBadge = (signal: string) => {
    if (signal.toUpperCase().includes("BUY")) return "bg-green-100 text-green-800";
    if (signal.toUpperCase().includes("SELL")) return "bg-red-100 text-red-800";
    if (signal.toUpperCase().includes("HOLD") || signal.toUpperCase().includes("UNDERWEIGHT")) return "bg-yellow-100 text-yellow-800";
    return "bg-gray-100 text-gray-800";
  };

/* ---------- types ---------- */
interface PredRow { ticker: string; predicted_spread_bps: number; current_spread_bps?: number; }
interface AlertRow { ticker: string; change_bps: number; direction: "widen" | "tighten"; message: string; }
interface TradePreviewRow { ticker: string; signal: string; trade_notional_usd: number; hedge_contracts?: number; }

/* ---------- component ---------- */
export default function CreditSpreadDashboard() {
  const [loading, setLoading] = useState(true);
  const [preds, setPreds] = useState<PredRow[]>([]);
  const [alerts, setAlerts] = useState<AlertRow[]>([]);
  const [tenor, setTenor] = useState("10Y");
  const [tenorYield, setTenorYield] = useState<number | undefined>(undefined);
  const [query, setQuery] = useState("");
  const [sortKey, setSortKey] = useState<"change" | "pred" | "curr">("change");
  const [tighten, setTighten] = useState(-10);
  const [widen, setWiden] = useState(10);
  const [riskPerBp, setRiskPerBp] = useState(1000);
  const [sdurYears, setSdurYears] = useState(5);
  const [preview, setPreview] = useState<TradePreviewRow[] | null>(null);

  const refresh = async () => {
    setLoading(true);
    try {
      const [p, a, y] = await Promise.all([
        getJSON<PredRow[]>("/api/predictions"),
        getJSON<AlertRow[]>("/api/alerts"),
        getJSON<{ tenor: string; yield_pct: number }>("/api/treasury"),
      ]);
      setPreds(p); setAlerts(a); setTenor(y.tenor); setTenorYield(y.yield_pct);
    } catch (e) { console.error(e); } finally { setLoading(false); }
  };

  useEffect(() => {
    refresh();
    const id = setInterval(refresh, 60_000);
    return () => clearInterval(id);
  }, []);

  const table = useMemo(() => {
    const rows = preds.map((r) => ({
      ...r,
      expected_change_bps: r.predicted_spread_bps - (r.current_spread_bps ?? r.predicted_spread_bps),
    }));
    const filtered = rows.filter((r) => r.ticker.toLowerCase().includes(query.toLowerCase()));
    const sorted = [...filtered].sort((a, b) => {
      if (sortKey === "change") return (b.expected_change_bps ?? 0) - (a.expected_change_bps ?? 0);
      if (sortKey === "pred") return (b.predicted_spread_bps ?? 0) - (a.predicted_spread_bps ?? 0);
      return (b.current_spread_bps ?? -Infinity) - (a.current_spread_bps ?? -Infinity);
    });
    return sorted;
  }, [preds, query, sortKey]);

  const chartData = useMemo(
    () => table.slice(0, 20).map((r) => ({
      name: r.ticker,
      predicted: r.predicted_spread_bps,
      current: r.current_spread_bps ?? r.predicted_spread_bps,
    })),
    [table]
  );

  const doPreview = async () => {
    try {
      const body = {
        risk_per_bp: riskPerBp,
        spread_duration_years: sdurYears,
        tighten_threshold_bps: tighten,
        widen_threshold_bps: widen,
      };
      const res = await postJSON<TradePreviewRow[]>("/api/trades/preview", body);
      setPreview(res);
    } catch (e) { console.error(e); }
  };

  const downloadCSV = (rows: any[], filename: string) => {
    const keys = Object.keys(rows[0] ?? {});
    const csv = [keys.join(",")]
      .concat(rows.map((r) => keys.map((k) => JSON.stringify(r[k] ?? "")).join(",")))
      .join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename; a.click(); URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen p-6">
      <div className="max-w-7xl mx-auto space-y-6">
        {/* Header */}
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-2xl font-bold">Credit Spread Dashboard</h1>
            <p className="text-sm text-slate-500">Live predictions, signals & trade sizing</p>
          </div>
          <div className="flex gap-2">
            <Button className="ui-btn ui-btn-outline" onClick={refresh}>
              <RefreshCcw className="w-4 h-4 mr-2" /> Refresh
            </Button>
            <Button className="ui-btn" onClick={() => downloadCSV(table, "issuer_predictions_view.csv")}>
              <Download className="w-4 h-4 mr-2" /> Export view
            </Button>
          </div>
        </div>

        {/* KPI cards */}
        <div className="flex w-full gap-4">
          <Card className="ui-card w-full">
            <CardHeader className="ui-card-header">
              <CardTitle className="ui-card-title text-black">Observed Benchmark</CardTitle>
            </CardHeader>
            <CardContent className="ui-card-content text-black">
              <div className="text-3xl font-semibold text-black">{tenor} {fmtPct(tenorYield)}</div>
              <div className="text-xs text-slate-500 text-black">Treasury yield</div>
            </CardContent>
          </Card>

          <Card className="ui-card w-full">
            <CardHeader className="ui-card-header">
              <CardTitle className="ui-card-title text-black">Names tracked</CardTitle>
            </CardHeader>
            <CardContent className="ui-card-content">
              <div className="text-3xl font-semibold text-black">{preds.length}</div>
              <div className="text-xs text-slate-500 text-black">issuers with predictions</div>
            </CardContent>
          </Card>

          <Card className="ui-card w-full">
            <CardHeader className="ui-card-header">
              <CardTitle className="ui-card-title text-black">Active alerts</CardTitle>
            </CardHeader>
            <CardContent className="ui-card-content">
              <div className="text-3xl font-semibold text-black">{alerts.length}</div>
              <div className="text-xs text-slate-500 text-black">widening/tightening signals</div>
            </CardContent>
          </Card>
        </div>

        {/* Controls */}
        <Card className="section">
          <CardContent className="section-content pt-6">
            <div className="flex justify-start items-center gap-4">
              <div className="flex flex-col justify-start items-start w-44">
                <label className="text-sm font-medium text-black">Search tickers</label>
                <Input className="ui-input w-full text-black" placeholder="e.g., WGO" value={query} onChange={(e)=>setQuery(e.target.value)} />
              </div>
            </div>

            <div className="grid md:grid-cols-3 gap-6 mt-6">
              <div className="space-y-2">
                <div className="flex justify-between">
                  <label className="text-sm font-medium text-black">Tighten threshold (bps)</label>
                  <span className="text-sm text-slate-600 text-black">{tighten}</span>
                </div>
                <Slider min={-50} max={0} step={1} value={[tighten]} onValueChange={(v)=>setTighten(v[0])} />
              </div>
              <div className="space-y-2">
                <div className="flex justify-between">
                  <label className="text-sm font-medium text-black">Widen threshold (bps)</label>
                  <span className="text-sm text-black">{widen}</span>
                </div>
                <Slider min={0} max={50} step={1} value={[widen]} onValueChange={(v)=>setWiden(v[0])} />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div className="space-y-2">
                  <label className="text-sm font-medium text-black">Risk per bp (USD)</label>
                  <Input className="ui-input text-black" type="number" value={riskPerBp} onChange={(e)=>setRiskPerBp(parseFloat(e.target.value||"0"))} />
                </div>
                <div className="space-y-2">
                  <label className="text-sm font-medium text-black">Spread duration (yrs)</label>
                  <Input className="ui-input text-black" type="number" step="0.5" value={sdurYears} onChange={(e)=>setSdurYears(parseFloat(e.target.value||"0"))} />
                </div>
              </div>
            </div>

            <div className="flex justify-end mt-4">
              <Button className="ui-btn" onClick={doPreview}>
                Create trade preview <ChevronRight className="w-4 h-4 ml-2" />
              </Button>
            </div>
          </CardContent>
        </Card>

        {/* Chart */}
        <Card className="section">
          <CardHeader className="section-header"><CardTitle>Top 20 – Predicted vs Current Spread</CardTitle></CardHeader>
          <CardContent className="section-content pt-2">
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="name" angle={-30} textAnchor="end" height={60} />
                  <YAxis />
                  <Tooltip formatter={(v:any)=>fmtBps(v)} />
                  <Bar dataKey="current" name="Current" fill="#8884d8" activeBar={<Rectangle fill="pink" stroke="blue" />}/>
                  <Bar dataKey="predicted" name="Predicted" fill="#82ca9d" activeBar={<Rectangle fill="gold" stroke="purple" />} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

      {/* Table */}
      <Card className="section text-black w-full">
        <CardHeader className="section-header">
          <CardTitle>Predictions & Signals</CardTitle>
        </CardHeader>
        <CardContent className="section-content px-0">
          <div className="overflow-x-auto w-full">
            <table className="min-w-full table-auto border-collapse">
              <thead className="bg-gray-100">
                <tr>
                  <th className="table-th text-left px-4 py-2">Ticker</th>
                  <th className="table-th text-right px-4 py-2">Current</th>
                  <th className="table-th text-right px-4 py-2">Predicted</th>
                  <th className="table-th text-right px-4 py-2">Δ (bps)</th>
                  <th className="table-th text-center px-4 py-2">Signal</th>
                </tr>
              </thead>
              <tbody>
                {table.filter(r => {
                     const dx = (r.predicted_spread_bps ?? 0) - (r.current_spread_bps ?? 0);
                     return dx > -120 && dx < 120 ? true : false
                    }).map((r, index) => {
                  const dx = (r.predicted_spread_bps ?? 0) - (r.current_spread_bps ?? 0);
                  const isTighten = dx <= tighten;
                  const isWiden = dx >= widen;

                  // Row color based on signal
                  const rowClass = isTighten
                    ? "bg-green-50"
                    : isWiden
                    ? "bg-red-50"
                    : "bg-white";

                  return (
                    <tr key={r.ticker ?? index} className={`table-row border-b`}>
                      <td className="table-td font-medium px-4 py-2">{r.ticker}</td>
                      <td className="table-td text-right px-4 py-2">{fmtBps(r.current_spread_bps)}</td>
                      <td className="table-td text-right px-4 py-2">{fmtBps(r.predicted_spread_bps)}</td>
                      <td className="table-td text-right px-4 py-2">{fmtBps(dx)}</td>
                      <td className="table-td text-center px-4 py-2">
                        {isTighten ? (
                          <Badge className="bg-green-700 text-white px-2 py-1 rounded">Overweight / Sell CDS</Badge>
                        ) : isWiden ? (
                          <Badge className="bg-red-700 text-white px-2 py-1 rounded">Underweight / Buy CDS</Badge>
                        ) : (
                          <Badge className="bg-grey-500 text-white px-2 py-1 rounded">Hold</Badge>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>


        {/* Alerts */}
        <Card className="section text-black">
          <CardHeader className="section-header"><CardTitle>Alerts</CardTitle></CardHeader>
          <CardContent className="section-content">
            {alerts.length === 0 && (
              <div className="flex items-center text-sm text-slate-500">
                <AlertCircle className="w-4 h-4 mr-2" /> No alerts.
              </div>
            )}
            <div className="grid md:grid-cols-2 gap-3 mt-2">
              {alerts.filter((a) => {
                  return a.change_bps > -120 && a.change_bps < 120 ? true : false
                  }).map((a, i) => (
                <div key={i} className="grid grid-cols-2 gap-4 rounded-xl border p-3 bg-white">
                  <div>
                    <div className="font-medium">{a.ticker}</div>
                    <div className="text-xs text-slate-500">{a.message}</div>
                  </div>
                  <Badge className={cls("ui-badge text-white flex justify-center items-center", a.change_bps > 0 ? "bg-green-700" : "bg-red-700")}>
                    {fmtBps(a.change_bps)} {a.change_bps > 0 ? <TrendingUp className="w-5 h-5 ml-1"/> : <TrendingDown className="w-5 h-5 ml-1"/>}
                  </Badge>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>



        {/* Trade preview */}
        {preview && (
          <Card className="section text-black w-full">
            <CardHeader className="section-header"><CardTitle>Trade Preview</CardTitle></CardHeader>
            <CardContent className="section-content w-full">

              <div className="overflow-auto">
                      <Table className="w-full">
                        <TableHeader>
                          <TableRow>
                            <TableHead>Ticker</TableHead>
                            <TableHead>Sector</TableHead>
                            <TableHead>Signal</TableHead>
                            <TableHead>Change (bps)</TableHead>
                            <TableHead>Risk per BP</TableHead>
                            <TableHead>Notional USD</TableHead>
                            <TableHead>Hedge Contracts</TableHead>
                            <TableHead>Notes</TableHead>
                          </TableRow>
                        </TableHeader>
                        <TableBody>
                          {preview.map((item) => (
                            <TableRow key={item.ticker}>
                              <TableCell>{item.ticker}</TableCell>
                              <TableCell>{item.sector}</TableCell>
                              <TableCell>
                                <span className={`px-2 py-1 rounded-full text-sm font-medium ${getSignalBadge(item.signal)}`}>
                                  {item.signal}
                                </span>
                              </TableCell>
                              <TableCell>{item.change_bps.toFixed(2)}</TableCell>
                              <TableCell>{item.inputs.risk_per_bp}</TableCell>
                              <TableCell>{item.sizing.notional_usd}</TableCell>
                              <TableCell>{item.sizing.hedge_contracts}</TableCell>
                              <TableCell>{item.notes}</TableCell>
                            </TableRow>
                          ))}
                        </TableBody>
                      </Table>
                    </div>
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  );
}
