import React, { useState } from 'react';
import { StudioScreen } from './components/StudioScreen';
import { UploadScreen } from './components/UploadScreen';
import { createDemoHeadBundle } from './three/createDemoHead';
import type { ReconstructionResult } from './types/rhinoplasty';

export const App: React.FC = () => {
  const [reconstruction, setReconstruction] = useState<ReconstructionResult | null>(() => {
    if (typeof window !== 'undefined' && new URLSearchParams(window.location.search).get('demo') === '1') {
      return createDemoHeadBundle().result;
    }
    return null;
  });

  const handleLaunchDemo = () => {
    const { result } = createDemoHeadBundle();
    setReconstruction(result);
  };

  if (!reconstruction) {
    return (
      <UploadScreen
        onModelReady={(res) => setReconstruction(res)}
        onLaunchDemo={handleLaunchDemo}
      />
    );
  }

  return (
    <StudioScreen
      reconstruction={reconstruction}
      onBackToUpload={() => setReconstruction(null)}
    />
  );
};

export default App;
