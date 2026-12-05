import React from 'react';
import type { MediaSlotId } from '../types/rhinoplasty';

interface PoseIllustrationProps {
  slotId: MediaSlotId;
}

export const PoseIllustration: React.FC<PoseIllustrationProps> = ({ slotId }) => {
  switch (slotId) {
    case 'front':
      return (
        <svg viewBox="0 0 80 80" className="pose-svg" aria-hidden="true">
          <circle cx="40" cy="40" r="36" fill="#f0fdfa" stroke="#99f6e4" strokeWidth="1.5" />
          <ellipse cx="40" cy="41" rx="19" ry="25" fill="#ffffff" stroke="#0f766e" strokeWidth="2.2" />
          <path d="M31 34 h5 M44 34 h5" stroke="#0f766e" strokeWidth="2" strokeLinecap="round" />
          <path d="M40 31 v15 l-3 2 h6" fill="none" stroke="#0f766e" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
          <path d="M34 54 q6 3 12 0" fill="none" stroke="#64748b" strokeWidth="1.8" strokeLinecap="round" />
          <line x1="40" y1="10" x2="40" y2="70" stroke="#0ea5e9" strokeWidth="1" strokeDasharray="3 3" />
        </svg>
      );
    case 'oblique_right':
      return (
        <svg viewBox="0 0 80 80" className="pose-svg" aria-hidden="true">
          <circle cx="40" cy="40" r="36" fill="#f0fdfa" stroke="#99f6e4" strokeWidth="1.5" />
          <ellipse cx="38" cy="41" rx="18" ry="24" fill="#ffffff" stroke="#0f766e" strokeWidth="2.2" />
          <path d="M39 34 h5 M49 34 h3" stroke="#0f766e" strokeWidth="2" strokeLinecap="round" />
          <path d="M45 31 l5 13 -5 3" fill="none" stroke="#0f766e" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
          <path d="M42 54 q5 2 8 -1" fill="none" stroke="#64748b" strokeWidth="1.8" strokeLinecap="round" />
          <path d="M57 22 l7 4 -3 6" fill="none" stroke="#0ea5e9" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case 'oblique_left':
      return (
        <svg viewBox="0 0 80 80" className="pose-svg" aria-hidden="true">
          <circle cx="40" cy="40" r="36" fill="#f0fdfa" stroke="#99f6e4" strokeWidth="1.5" />
          <ellipse cx="42" cy="41" rx="18" ry="24" fill="#ffffff" stroke="#0f766e" strokeWidth="2.2" />
          <path d="M28 34 h3 M36 34 h5" stroke="#0f766e" strokeWidth="2" strokeLinecap="round" />
          <path d="M35 31 l-5 13 5 3" fill="none" stroke="#0f766e" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
          <path d="M30 53 q3 3 8 1" fill="none" stroke="#64748b" strokeWidth="1.8" strokeLinecap="round" />
          <path d="M23 22 l-7 4 3 6" fill="none" stroke="#0ea5e9" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case 'profile_right':
      return (
        <svg viewBox="0 0 80 80" className="pose-svg" aria-hidden="true">
          <circle cx="40" cy="40" r="36" fill="#f8fafc" stroke="#cbd5e1" strokeWidth="1.5" />
          <path
            d="M27 64 C22 54 22 25 38 18 C48 15 53 23 53 31 L60 44 L54 47 L55 52 L51 54 L52 59 C47 64 36 65 27 64 Z"
            fill="#ffffff"
            stroke="#0f766e"
            strokeWidth="2.2"
            strokeLinejoin="round"
          />
          <circle cx="48" cy="34" r="1.8" fill="#0f766e" />
        </svg>
      );
    case 'profile_left':
      return (
        <svg viewBox="0 0 80 80" className="pose-svg" aria-hidden="true">
          <circle cx="40" cy="40" r="36" fill="#f8fafc" stroke="#cbd5e1" strokeWidth="1.5" />
          <path
            d="M53 64 C58 54 58 25 42 18 C32 15 27 23 27 31 L20 44 L26 47 L25 52 L29 54 L28 59 C33 64 44 65 53 64 Z"
            fill="#ffffff"
            stroke="#0f766e"
            strokeWidth="2.2"
            strokeLinejoin="round"
          />
          <circle cx="32" cy="34" r="1.8" fill="#0f766e" />
        </svg>
      );
    case 'bottom':
      return (
        <svg viewBox="0 0 80 80" className="pose-svg" aria-hidden="true">
          <circle cx="40" cy="40" r="36" fill="#f0fdfa" stroke="#99f6e4" strokeWidth="1.5" />
          <ellipse cx="40" cy="44" rx="20" ry="18" fill="#ffffff" stroke="#0f766e" strokeWidth="2.2" />
          <path d="M29 48 L40 27 L51 48 Q40 53 29 48 Z" fill="#f8fafc" stroke="#0f766e" strokeWidth="2" strokeLinejoin="round" />
          <ellipse cx="35.5" cy="46" rx="2.6" ry="3.6" fill="#0f766e" />
          <ellipse cx="44.5" cy="46" rx="2.6" ry="3.6" fill="#0f766e" />
          <path d="M40 12 v9 M36 16 l4 -4 4 4" fill="none" stroke="#0ea5e9" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case 'video':
      return (
        <svg viewBox="0 0 80 80" className="pose-svg" aria-hidden="true">
          <circle cx="40" cy="40" r="36" fill="#eff6ff" stroke="#bfdbfe" strokeWidth="1.5" />
          <ellipse cx="40" cy="39" rx="15" ry="20" fill="#ffffff" stroke="#0284c7" strokeWidth="2" />
          <path d="M16 58 Q40 69 64 58" fill="none" stroke="#0284c7" strokeWidth="2.2" strokeLinecap="round" />
          <path d="M21 54 l-6 4 5 5 M59 54 l6 4 -5 5" fill="none" stroke="#0284c7" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
          <polygon points="36,33 36,45 47,39" fill="#0284c7" />
        </svg>
      );
  }
};
