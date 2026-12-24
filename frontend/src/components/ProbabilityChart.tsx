import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { ProbabilityBreakdown } from '../types/api';

interface ProbabilityChartProps {
  probabilities: ProbabilityBreakdown;
}

export const ProbabilityChart: React.FC<ProbabilityChartProps> = ({ probabilities }) => {
  const data = [
    {
      label: 'TRUE',
      probability: Number((probabilities.TRUE * 100).toFixed(2)),
      color: '#10B981',
    },
    {
      label: 'FALSE',
      probability: Number((probabilities.FALSE * 100).toFixed(2)),
      color: '#F43F5E',
    },
  ];

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between text-sm">
        <span className="font-medium text-slate-300">Class Probability Distribution</span>
        <div className="flex gap-4 font-mono text-xs">
          <span className="text-emerald-300">P(TRUE): {(probabilities.TRUE * 100).toFixed(1)}%</span>
          <span className="text-rose-300">P(FALSE): {(probabilities.FALSE * 100).toFixed(1)}%</span>
        </div>
      </div>

      <div className="h-40 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ top: 4, right: 20, left: 10, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" horizontal={false} />
            <XAxis
              type="number"
              domain={[0, 100]}
              tickFormatter={(v) => `${v}%`}
              stroke="#94A3B8"
              fontSize={12}
            />
            <YAxis type="category" dataKey="label" stroke="#CBD5E1" fontSize={12} width={54} />
            <Tooltip
              formatter={(value) => [`${value}%`, 'Probability']}
              contentStyle={{
                backgroundColor: '#0B1224',
                border: '1px solid rgba(148,163,184,0.25)',
                borderRadius: '0.5rem',
                color: '#F1F5F9',
              }}
            />
            <Bar dataKey="probability" radius={[0, 6, 6, 0]} barSize={24}>
              {data.map((entry) => (
                <Cell key={entry.label} fill={entry.color} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};
