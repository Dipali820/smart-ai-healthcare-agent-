export default function EmergencyBanner() {
  return (
    <div role="note" className="bg-red-600 px-4 py-1.5 text-center text-xs font-medium text-white sm:text-sm">
      Medical emergency? Call{" "}
      <a href="tel:112" className="font-bold underline underline-offset-2">
        112
      </a>{" "}
      (India) or your local emergency number now. Do not wait for an online answer.
    </div>
  );
}
