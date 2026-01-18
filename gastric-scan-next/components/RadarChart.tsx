import React from 'react';

interface RadarChartProps {
  data: number[]; // values 0-100
  labels: string[];
  color?: string;
}

export const RadarChart: React.FC<RadarChartProps> = React.memo(({ data, labels, color = '#3b82f6' }) => {
  const size = 180;
  const center = size / 2;
  const radius = 60;
  const numPoints = data.length;
  const angleStep = (Math.PI * 2) / numPoints;

  // Calculate points
  const getPoint = (value: number, index: number) => {
    const angle = index * angleStep - Math.PI / 2; // Start from top
    const r = (value / 100) * radius;
    const x = center + r * Math.cos(angle);
    const y = center + r * Math.sin(angle);
    return { x, y, angle };
  };

  const polyPoints = data.map((v, i) => {
    const p = getPoint(v, i);
    return `${p.x},${p.y}`;
  }).join(' ');
  
  // Background Grid
  const levels = [25, 50, 75, 100];

  return (
    <div className="flex justify-center items-center py-2 relative select-none">
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="overflow-visible">
        {/* Grid Circles/Polygons */}
        {levels.map((l) => {
          const r = (l / 100) * radius;
          const points = Array.from({ length: numPoints }).map((_, i) => {
            const angle = i * angleStep - Math.PI / 2;
            return `${center + r * Math.cos(angle)},${center + r * Math.sin(angle)}`;
          }).join(' ');
          
          return (
            <polygon
              key={l}
              points={points}
              fill="none"
              stroke="#222"
              strokeWidth="1"
              strokeDasharray={l === 100 ? "0" : "2 2"}
            />
          );
        })}
        
        {/* Axes */}
        {Array.from({ length: numPoints }).map((_, i) => {
            const p = getPoint(100, i);
            return (
              <line 
                key={i} 
                x1={center} y1={center} 
                x2={p.x} y2={p.y} 
                stroke="#222" 
                strokeWidth="1" 
              />
            );
        })}

        {/* Data Polygon */}
        <polygon
          points={polyPoints}
          fill={color}
          fillOpacity="0.25"
          stroke={color}
          strokeWidth="2"
          className="drop-shadow-[0_0_15px_currentColor] transition-all duration-700 ease-out"
        />
        
        {/* Data Points */}
        {data.map((v, i) => {
           const p = getPoint(v, i);
           return (
             <circle 
               key={i} 
               cx={p.x} cy={p.y} r="2.5" 
               fill="#000" stroke={color} strokeWidth="1.5" 
               className="transition-all duration-700" 
             />
           );
        })}

        {/* Labels - Circular Placement */}
        {labels.map((label, i) => {
          const p = getPoint(100, i);
          const labelRadius = radius + 15;
          const lx = center + labelRadius * Math.cos(p.angle);
          const ly = center + labelRadius * Math.sin(p.angle);
          
          // Adjust text alignment based on position
          // let textAnchor = "middle";
          let textAnchor: "end" | "start" | "inherit" | "middle" | undefined = "middle";
          if (Math.cos(p.angle) > 0.1) textAnchor = "start";
          else if (Math.cos(p.angle) < -0.1) textAnchor = "end";

          return (
            <text 
              key={i}
              x={lx} y={ly} 
              textAnchor={textAnchor} 
              fill="#555" 
              fontSize="8" 
              fontFamily="monospace" 
              fontWeight="black"
              className="uppercase tracking-tighter"
              dominantBaseline="middle"
            >
              {label}
            </text>
          );
        })}
      </svg>
    </div>
  );
});

RadarChart.displayName = 'RadarChart';
