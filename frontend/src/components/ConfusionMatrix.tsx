import { classColor } from "./ui";

/** Rows are the actual class, columns the predicted class, matching the training sidecar layout. */
export default function ConfusionMatrix({
  matrix,
  order,
  title,
}: {
  matrix: number[][];
  order: string[];
  title?: string;
}) {
  const largest = Math.max(...matrix.flat(), 1);

  return (
    <div>
      {title && <p className="label">{title}</p>}
      <table className="data">
        <thead>
          <tr>
            <th className="w-24">actual \ pred</th>
            {order.map((name) => (
              <th key={name} className="text-center">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-sm" style={{ background: classColor(name) }} />
                  {name}
                </span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={order[i]}>
              <td className="font-medium">{order[i]}</td>
              {row.map((count, j) => (
                <td key={j} className="text-center tabular-nums">
                  <span
                    className="inline-flex min-w-8 justify-center rounded px-1.5 py-0.5 text-xs"
                    style={{
                      background: i === j ? classColor(order[j]) : "#334155",
                      opacity: count === 0 ? 0.18 : 0.25 + 0.75 * (count / largest),
                      color: count === 0 ? "#94a3b8" : "#f8fafc",
                    }}
                    title={`${order[i]} → ${order[j]}: ${count}`}
                  >
                    {count}
                  </span>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
