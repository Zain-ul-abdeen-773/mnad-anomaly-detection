import { NavLink, Route, Routes } from "react-router-dom";
import { PageHead } from "../components/ui";
import Replay from "./demo/Replay";
import RunModel from "./demo/RunModel";

export default function Demo() {
  return (
    <>
      <PageHead title="Demo"
        lead="Run the trained model on recorded test footage or on a clip of your own, or replay the logged scores of every test video through the alert rule." />
      <div className="container">
        <ul className="nav nav-underline mb-4" role="tablist">
          <li className="nav-item"><NavLink end to="/demo" className="nav-link">Run the model</NavLink></li>
          <li className="nav-item"><NavLink to="/demo/replay" className="nav-link">Replay test videos</NavLink></li>
        </ul>
        <Routes>
          <Route index element={<RunModel />} />
          <Route path="replay" element={<Replay />} />
        </Routes>
      </div>
    </>
  );
}
