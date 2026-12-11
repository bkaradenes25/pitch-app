import { useEffect, useState } from "react";
import { PitchBackdrop } from "./components/PitchBackdrop";
import { applyTheme, readTheme, type Theme } from "./theme";
import { Live } from "./views/Live";
import { Replay } from "./views/Replay";
import { Sandbox } from "./views/Sandbox";
import { Tunnel } from "./views/Tunnel";

type Tab = "live" | "sandbox" | "replay" | "tunnel";

export default function App() {
  const [tab, setTab] = useState<Tab>("sandbox");
  const [theme, setTheme] = useState<Theme>(readTheme);
  useEffect(() => applyTheme(theme), [theme]);
  const tabClass = (t: Tab) => (tab === t ? "on" : "");
  return (
    <>
    <PitchBackdrop theme={theme} />
    <div className="app">
      <header>
        <h1>⚾ Pitch Recommender</h1>
        <nav>
          <button className={tabClass("live")} onClick={() => setTab("live")}>
            Live games
          </button>
          <button className={tabClass("sandbox")} onClick={() => setTab("sandbox")}>
            Sandbox
          </button>
          <button className={tabClass("tunnel")} onClick={() => setTab("tunnel")}>
            Tunneling
          </button>
          <button className={tabClass("replay")} onClick={() => setTab("replay")}>
            Replay &amp; Scoreboard
          </button>
          <button
            className="theme-toggle"
            aria-label={theme === "night" ? "Switch to day theme" : "Switch to night theme"}
            onClick={() => setTheme(theme === "night" ? "day" : "night")}
          >
            {theme === "night" ? "🌙 Night game" : "☀️ Day game"}
          </button>
        </nav>
      </header>
      {tab === "live" ? <Live /> : tab === "replay" ? <Replay /> : tab === "tunnel" ? <Tunnel /> : <Sandbox />}
    </div>
    </>
  );
}
