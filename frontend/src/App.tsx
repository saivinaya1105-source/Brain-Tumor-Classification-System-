import { Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import PredictPage from "./pages/PredictPage";
import HistoryPage from "./pages/HistoryPage";
import BenchmarkPage from "./pages/BenchmarkPage";
import ProjectPage from "./pages/ProjectPage";

export default function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<PredictPage />} />
        <Route path="/history" element={<HistoryPage />} />
        <Route path="/benchmark" element={<BenchmarkPage />} />
        <Route path="/project" element={<ProjectPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Layout>
  );
}
