import { useWeb } from "../../lib/data";
import { SectionHead } from "../Analysis";

const CAPTIONS: Record<string, { title: string; text: string }> = {
  "score_decomposition.png": { title: "What drives the score", text: "Frame AUC of every memory model from prediction error alone, from memory distance alone, and from the fused score the paper uses. On Ped2 prediction the distance alone is close to chance." },
  "localisation_maps.png": { title: "Where the signal comes from", text: "Abnormal Ped2 frames with the prediction error, the memory distance map and the nearest memory item at each position. The prediction error outlines the cyclists and the cart; the distance map mostly does not." },
  "localisation_alerts.png": { title: "Alert boxes", text: "Ped2 alert frames at the default setting: the alert box (red), the ground-truth region (green) and the crop. Top row: the first alerts, on target. Bottom row: the alerts with the lowest overlap." },
  "failure_cases.png": { title: "Failure cases", text: "The Ped2 frames scored most wrongly: normal frames with high scores (false-alarm risk) and abnormal frames with near-zero scores (missed), with their prediction error." },
  "memory_attention.png": { title: "Memory reads on one frame", text: "Read weight of each of the ten memory items across an abnormal Ped2 frame. The weights stay between 0.04 and 0.27, close to the uniform 0.1." },
  "memory_space.png": { title: "Query space", text: "How close queries sit to their nearest item (normal and abnormal frames almost identical), which items are nearest (only two), and how similar the items are after 2 and 20 epochs." },
};

export default function Figures() {
  const web = useWeb();
  const images = web.media.filter((m) => m.endsWith(".png"));
  return (
    <>
      <SectionHead title="Figures" lead="Qualitative results from the report. Open any figure at full size." />
      <div className="row g-3">
        {images.map((m) => {
          const info = CAPTIONS[m] ?? { title: m.replace(/_/g, " ").replace(".png", ""), text: "" };
          return (
            <div className="col-lg-6" key={m}>
              <div className="card h-100 overflow-hidden">
                <a href={`media/${m}`} target="_blank" rel="noreferrer" className="d-block bg-white border-bottom">
                  <img src={`media/${m}`} alt={info.title} loading="lazy" className="w-100 d-block" style={{ maxHeight: 460, objectFit: "contain" }} />
                </a>
                <div className="card-body">
                  <h3 className="h6 mb-1">{info.title}</h3>
                  <p className="small text-secondary m-0">{info.text}</p>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </>
  );
}
